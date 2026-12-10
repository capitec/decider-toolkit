import asyncio
import typing as t
from datetime import datetime, timezone

import polars as pl
from sqlalchemy import select, delete
from sqlalchemy.dialects.postgresql import insert

from decikit.pipeline import PolarsSchema
from decikit.pipeline.registry import ref
from dsp_decikit.datasets import Dataset

from .core import (
    DatasetStore,
    DatasetStoreCapabilities,
    PaginatedResponse,
    TableInfo,
    TableNotFoundError,
)
from .query_engine import QueryEngine


class QueryStore(DatasetStore):
    """A store whose tables are saved queries (kept in the app database), run through an engine and cached by it."""

    type: t.Literal["query"] = "query"
    _SUPPORTED_CAPABILITIES: t.ClassVar[t.Set[DatasetStoreCapabilities]] = {
        DatasetStoreCapabilities.DISCOVERY,
        DatasetStoreCapabilities.SEARCH,
        DatasetStoreCapabilities.PREVIEW,
        DatasetStoreCapabilities.QUERY,
    }
    engine: ref(QueryEngine)

    async def _rows(self, name: t.Optional[str] = None):
        from dsp_decikit.db.session import db_session
        from dsp_decikit.db.models import DatasetQuery

        query = select(DatasetQuery).where(DatasetQuery.store == self._name)
        if name is not None:
            query = query.where(DatasetQuery.name == name)
        async with db_session() as session:
            return (await session.execute(query)).scalars().all()

    async def _row(self, name: str):
        rows = await self._rows(name)
        if not rows:
            raise TableNotFoundError(f"Query '{name}' not found in '{self._name}'")
        return rows[0]

    async def save_query(self, name: str, sql: str, row_limit: int, user_id: t.Optional[t.Any]) -> None:
        """Create the query, or replace its SQL and limit; raises `InvalidQueryError` for an unsafe query."""
        from dsp_decikit.db.session import db_session
        from dsp_decikit.db.models import DatasetQuery

        self.engine.check(sql, row_limit)
        now = datetime.now(timezone.utc)
        stmt = insert(DatasetQuery).values(
            store=self._name, name=name, sql=sql, row_limit=row_limit, created_by=user_id, created_at=now, updated_at=now
        )
        stmt = stmt.on_conflict_do_update(
            constraint="uq_dataset_query_store_name", set_={"sql": sql, "row_limit": row_limit, "updated_at": now}
        )
        async with db_session() as session:
            await session.execute(stmt)
            await session.commit()

    async def delete_query(self, name: str) -> None:
        from dsp_decikit.db.session import db_session
        from dsp_decikit.db.models import DatasetQuery

        await self._row(name)
        async with db_session() as session:
            await session.execute(
                delete(DatasetQuery).where(DatasetQuery.store == self._name, DatasetQuery.name == name)
            )
            await session.commit()

    @staticmethod
    def _page(names: t.List[str], page: int, page_size: int) -> PaginatedResponse:
        start = (page - 1) * page_size
        return PaginatedResponse(
            items=names[start : start + page_size],
            total_count=len(names),
            page=page,
            page_size=page_size,
            has_next=start + page_size < len(names),
            has_previous=page > 1,
        )

    async def list_tables(self, page: int = 1, page_size: int = 100) -> PaginatedResponse:
        return self._page(sorted(r.name for r in await self._rows()), page, page_size)

    async def search_tables(self, query: str, page: int = 1, page_size: int = 100) -> PaginatedResponse:
        found = sorted(r.name for r in await self._rows() if query.lower() in r.name.lower())
        return self._page(found, page, page_size)

    async def to_lazyframe(self, table_name: str, refresh: bool = False) -> pl.LazyFrame:
        row = await self._row(table_name)
        dataset = await asyncio.to_thread(self.engine.run, row.sql, row.row_limit, refresh)
        return dataset.scan()

    async def get_dataset(self, table_name: str) -> Dataset:
        row = await self._row(table_name)
        return await asyncio.to_thread(self.engine.run, row.sql, row.row_limit)

    async def get_columns(self, table_name: str) -> PolarsSchema:
        return PolarsSchema.from_polars((await self.to_lazyframe(table_name)).collect_schema())

    async def get_table_info(self, table_name: str) -> TableInfo:
        row = await self._row(table_name)
        return TableInfo(name=table_name, last_modified=row.updated_at.isoformat())
