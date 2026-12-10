import typing as t

import sqlglot
from sqlglot import exp

from decikit.pipeline import PolarsSchema
from dsp_decikit.datasets import Dataset

from .core import (
    DatasetStore,
    DatasetStoreList,
    DatasetStoreInfo,
    DatasetStoreTablesResponse,
    DatasetStoreSearchResponse,
    PaginationInfo,
    DatasetStoreCapabilities,
    TableDetailResponse,
    TablePreviewResponse,
    TablePreviewData,
    TableInfo,
    DatasetStoreError,
    DatasetStoreNotFoundError,
    TableNotFoundError,
    AccessDeniedError,
    Permission,
    PaginatedResponse,
)
from dsp_decikit.cache.keys import CacheKeys
from .settings import DatasetStoresSettings

_ALL = 10**9


class DatasetStoreManager:
    """Manager for handling multiple configured dataset stores"""

    def __init__(self, settings: DatasetStoresSettings, teams: t.Optional[t.AbstractSet[str]] = None):
        self.settings = settings
        self.teams = teams  # None = unrestricted
        self._cache = None  # Lazy loaded to avoid circular imports

    @property
    def cache(self):
        """Lazy-loaded cache to avoid circular imports"""
        if self._cache is None:
            from dsp_decikit.settings import settings

            self._cache = settings.cache.create()
        return self._cache

    def check(self, name: str, table: t.Optional[str] = None, need: Permission = Permission.READ) -> None:
        """Raise unless the user has `need` on the table (or on the store when table is None).

        Unreadable stores and tables look missing, so their names don't leak.
        """
        store = self.settings.sources.get(name)
        have = store.permission(self.teams, table) if store else Permission.NONE
        if table is not None and ("/" in table or "\\" in table):
            have = Permission.NONE
        if have == Permission.NONE:
            if table is None or not store:
                raise DatasetStoreNotFoundError(f"Dataset store '{name}' is not configured")
            raise TableNotFoundError(f"Table '{table}' not found in '{name}'")
        if have < need:
            raise AccessDeniedError(f"You only have read access to {table or name!r} in '{name}'")

    def check_sql(self, sql: str, table: str) -> None:
        """Raise unless a restricted user's `sql` is one SELECT that reads only `table`.

        File readers (read_csv, read_parquet, ...) and any other table function would bypass the table checks.
        """
        if self.teams is None:
            return
        try:
            statements = sqlglot.parse(sql)
        except sqlglot.errors.SqlglotError as e:
            raise AccessDeniedError(f"Could not parse the query: {e}") from e
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            raise AccessDeniedError("Only a single SELECT statement is allowed")
        tree = statements[0]
        ctes = {cte.alias for cte in tree.find_all(exp.CTE)}
        for node in tree.find_all(exp.Table, exp.Unnest, exp.Lateral):
            alias = node.args.get("alias")
            # Polars reads a quoted name it cannot resolve (and E'...') as a file, so only `table` may be quoted.
            if not (
                isinstance(node, exp.Table)
                and isinstance(node.this, exp.Identifier)
                and not node.args.get("db")
                and (node.name == table or (node.name in ctes and not node.this.quoted))
                and not (alias and alias.this and alias.this.quoted)
            ):
                raise AccessDeniedError(f"SQL may only read the table '{table}'")

    def get_dataset_store(self, name: str) -> DatasetStore:
        """Get a configured dataset store by name"""
        self.check(name)
        return self.settings.sources[name].model_copy()

    async def get_dataset(self, name: str, table: str) -> Dataset:
        """The table as a `Dataset`, for callers that name it in a run; the user must be able to read it."""
        self.check(name, table)
        return await self.settings.sources[name].model_copy().get_dataset(table)

    def _query_store(self, name: str, table: str):
        self.check(name, table, Permission.EDIT)
        store = self.get_dataset_store(name)
        if DatasetStoreCapabilities.QUERY not in store.capabilities():
            raise DatasetStoreError(f"Dataset store '{name}' does not hold saved queries")
        return store

    async def save_query(self, name: str, table: str, sql: str, row_limit: int, user_id: t.Any) -> None:
        """Create or replace a saved query; the user needs edit permission on `table`."""
        await self._query_store(name, table).save_query(table, sql, row_limit, user_id)

    async def delete_query(self, name: str, table: str) -> None:
        await self._query_store(name, table).delete_query(table)

    async def _visible_page(self, name: str, names: t.List[str], page: int, page_size: int) -> PaginatedResponse:
        store = self.settings.sources[name]
        names = sorted(n for n in names if store.permission(self.teams, n) != Permission.NONE)
        start = (page - 1) * page_size
        return PaginatedResponse(
            items=names[start : start + page_size],
            total_count=len(names),
            page=page,
            page_size=page_size,
            has_next=start + page_size < len(names),
            has_previous=page > 1,
        )

    def list_dataset_stores(self) -> DatasetStoreList:
        """List all configured dataset stores with their metadata"""
        dataset_stores = []

        for name, config in self.settings.get_enabled_dataset_stores().items():
            if config.permission(self.teams) == Permission.NONE:
                continue
            dataset_store_info = DatasetStoreInfo(
                name=name,
                type=config.type,
                display_name=config.display_name or name.replace("_", " ").title(),
                description=config.description,
                icon=config.icon,
                capabilities=config.capabilities(),
                can_edit=config.permission(self.teams) == Permission.EDIT,
            )
            dataset_stores.append(dataset_store_info)

        return DatasetStoreList(dataset_stores=dataset_stores)

    def get_dataset_stores_by_capability(self, capability: str) -> DatasetStoreList:
        """Get dataset stores that support a specific capability"""
        all_sources = self.list_dataset_stores()
        filtered_sources = [
            ds
            for ds in all_sources.dataset_stores
            if DatasetStoreCapabilities(capability) in ds.capabilities
        ]
        return DatasetStoreList(dataset_stores=filtered_sources)

    async def get_dataset_store_tables(
        self, name: str, page: int = 1, page_size: int = 50
    ) -> DatasetStoreTablesResponse:
        """Get tables from a specific dataset store"""
        dataset_store = self.get_dataset_store(name)
        everything = await dataset_store.list_tables(page=1, page_size=_ALL)
        response = await self._visible_page(name, everything.items, page, page_size)

        return DatasetStoreTablesResponse(
            dataset_store=name,
            tables=response.items,
            pagination=PaginationInfo(
                page=response.page,
                page_size=response.page_size,
                total_count=response.total_count,
                has_next=response.has_next,
                has_previous=response.has_previous,
            ),
        )

    async def search_dataset_store_tables(
        self, name: str, query: str, page: int = 1, page_size: int = 50
    ) -> DatasetStoreSearchResponse:
        """Search tables in a specific dataset store"""
        dataset_store = self.get_dataset_store(name)
        everything = await dataset_store.search_tables(query=query, page=1, page_size=_ALL)
        response = await self._visible_page(name, everything.items, page, page_size)

        return DatasetStoreSearchResponse(
            dataset_store=name,
            query=query,
            tables=response.items,
            pagination=PaginationInfo(
                page=response.page,
                page_size=response.page_size,
                total_count=response.total_count,
                has_next=response.has_next,
                has_previous=response.has_previous,
            ),
        )

    async def get_table_info(
        self, dataset_store_name: str, table_name: str
    ) -> TableDetailResponse:
        """Get detailed information about a specific table"""
        self.check(dataset_store_name, table_name)
        dataset_store = self.get_dataset_store(dataset_store_name)

        # Get table info and schema
        table_info = await dataset_store.get_table_info(table_name)
        schema = await dataset_store.get_columns(table_name)

        return TableDetailResponse(
            dataset_store=dataset_store_name,
            table=table_name,
            info=table_info,
            table_schema=schema,
        )

    async def preview_table_data(
        self, dataset_store_name: str, table_name: str, limit: int = 100, refresh: bool = False
    ) -> TablePreviewResponse:
        """Get a preview of table data; `refresh` re-runs a query table instead of reusing its cached result."""
        self.check(dataset_store_name, table_name, Permission.EDIT if refresh else Permission.READ)
        refresh = refresh and DatasetStoreCapabilities.QUERY in self.settings.sources[dataset_store_name].capabilities()
        # Get dataset_store config to respect its limits and cache settings
        dataset_store_config = self.settings.sources.get(dataset_store_name)
        if not dataset_store_config:
            raise DatasetStoreNotFoundError(
                f"Dataset store '{dataset_store_name}' is not configured"
            )

        limit = min(limit, dataset_store_config.max_preview_rows)

        # Check cache first (if caching is enabled)
        cache_key = CacheKeys.dataset_store_preview(dataset_store_name, table_name, limit)
        if dataset_store_config.cache_ttl_seconds > 0 and not refresh:
            try:
                cached_preview = await self.cache.get(cache_key)
                return TablePreviewResponse.model_validate(cached_preview)
            except KeyError:
                pass  # Not in cache, proceed to fetch
            except Exception:
                # Bad cache data (validation failed) - delete and regenerate
                try:
                    await self.cache.delete(cache_key)
                except Exception:
                    pass  # Ignore cache delete errors

        dataset_store = self.get_dataset_store(dataset_store_name)

        try:
            # Use faster sampling method if available, otherwise fallback to regular method

            lazy_frame = await dataset_store.to_lazyframe(table_name, refresh=True) if refresh else await dataset_store.to_lazyframe(table_name)
            preview_df = lazy_frame.limit(limit).collect()

            # Convert to structured data format with JSON serialization
            def make_json_serializable(value):
                """Convert any value to JSON serializable format"""
                if value is None:
                    return None
                elif hasattr(value, "isoformat"):  # datetime, date, time objects
                    return value.isoformat()
                elif isinstance(value, (bytes, bytearray)):
                    return value.decode("utf-8", errors="replace")
                elif hasattr(value, "item"):  # numpy types
                    return value.item()
                elif hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
                    return list(value)
                elif hasattr(value, "__dict__"):  # Complex objects
                    return str(value)
                else:
                    try:
                        # Test JSON serialization
                        import json

                        json.dumps(value)
                        return value
                    except (TypeError, ValueError):
                        return str(value)

            serializable_rows = []
            for row in preview_df.rows():
                serializable_row = [make_json_serializable(value) for value in row]
                serializable_rows.append(serializable_row)

            data = TablePreviewData(
                columns=preview_df.columns,
                rows=serializable_rows,
                row_count=len(serializable_rows),
                total_columns=len(preview_df.columns),
            )

            response = TablePreviewResponse(
                dataset_store=dataset_store_name, table=table_name, limit=limit, data=data
            )

            # Cache using dataset_store-specific TTL (if caching is enabled)
            if dataset_store_config.cache_ttl_seconds > 0:
                await self.cache.put(
                    cache_key,
                    response.model_dump(),
                    expire_seconds=dataset_store_config.cache_ttl_seconds,
                )
            return response

        except (DatasetStoreNotFoundError, TableNotFoundError):
            # Re-raise "not found" errors as-is
            raise
        except Exception as e:
            # Wrap other errors but don't convert validation errors
            raise DatasetStoreError(f"Failed to preview table data: {e}")
