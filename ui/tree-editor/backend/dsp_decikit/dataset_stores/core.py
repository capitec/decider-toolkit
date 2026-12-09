import typing as t
from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum, IntEnum
from fnmatch import fnmatchcase
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from decikit.pipeline import PolarsSchema
from decikit.pipeline.registry import BaseRegistryModule
from dsp_decikit.datasets import Dataset


@dataclass
class TableInfo:
    """Information about a table in the dataset_store"""

    name: str
    row_count: t.Optional[int] = None
    size_bytes: t.Optional[int] = None
    last_modified: t.Optional[str] = None


@dataclass
class PaginatedResponse:
    """Paginated response for table listings"""

    items: t.List[str]
    total_count: int
    page: int
    page_size: int
    has_next: bool
    has_previous: bool


class DatasetStoreInfo(BaseModel):
    """Information about a configured dataset store"""

    name: str
    type: str
    display_name: str
    description: t.Optional[str] = None
    icon: t.Optional[str] = None
    capabilities: t.Set["DatasetStoreCapabilities"]
    can_edit: bool = True


class DatasetStoreList(BaseModel):
    """List of configured dataset stores"""

    dataset_stores: t.List[DatasetStoreInfo]


class DatasetStoreTablesResponse(BaseModel):
    """Response containing tables from a dataset store"""

    dataset_store: str
    tables: t.List[str]
    pagination: "PaginationInfo"


class DatasetStoreSearchResponse(BaseModel):
    """Response containing search results for tables from a dataset store"""

    dataset_store: str
    query: str
    tables: t.List[str]
    pagination: "PaginationInfo"


class PaginationInfo(BaseModel):
    """Pagination information"""

    page: int
    page_size: int
    total_count: int
    has_next: bool
    has_previous: bool


class TableDetailResponse(BaseModel):
    """Detailed information about a table"""

    dataset_store: str
    table: str
    info: TableInfo
    table_schema: PolarsSchema


class TablePreviewData(BaseModel):
    """Preview data for a table"""

    columns: t.List[str]
    rows: t.List[t.List[t.Any]]
    row_count: int
    total_columns: int


class TablePreviewDataColumnar(BaseModel):
    """Columnar preview data for more efficient transfer of large datasets"""

    columns: t.List[str]
    data: t.Dict[str, t.List[t.Any]]  # Column name -> column values
    row_count: int
    total_columns: int


class TablePreviewResponseColumnar(BaseModel):
    """Response containing table preview data in columnar format"""

    dataset_store: str
    table: str
    limit: int
    data: TablePreviewDataColumnar


class TablePreviewResponse(BaseModel):
    """Response containing table preview data"""

    dataset_store: str
    table: str
    limit: int
    data: TablePreviewData


class DatasetStoreCapabilities(str, Enum):
    """Capabilities that a dataset store can support"""

    UPLOAD = "upload"
    DISCOVERY = "discovery"
    SEARCH = "search"
    PREVIEW = "preview"
    QUERY = "query"


class Permission(IntEnum):
    NONE = 0
    READ = 1
    EDIT = 2


class AccessRule(BaseModel):
    """Grants `teams` read or edit on the tables matching any `tables` pattern (fnmatch, e.g. `risk_*`)."""

    teams: t.List[str]
    tables: t.List[str] = ["*"]
    permission: t.Literal["read", "edit"] = "read"


class DatasetStore(BaseRegistryModule, root=True, group="dataset_stores"):
    """A place that holds many tables: its configuration plus the means to list, search and read them."""

    model_config = ConfigDict(extra="forbid")
    _SUPPORTED_CAPABILITIES: t.ClassVar[t.Set[DatasetStoreCapabilities]] = set()
    _cache: t.Any = PrivateAttr(default=None)
    _name: str = PrivateAttr(default="")
    display_name: t.Optional[str] = None
    description: t.Optional[str] = None
    icon: t.Optional[str] = None
    disable_capabilities: t.Set[DatasetStoreCapabilities] = Field(
        default_factory=set,
        description="Set of capabilities to disable for this dataset store",
    )
    access: t.Optional[t.List[AccessRule]] = Field(
        default=None,
        description="Who may read or edit which tables. Unset means open to every signed-in user.",
    )
    max_preview_rows: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of rows to return in data previews",
    )
    cache_ttl_seconds: int = Field(
        default=600,
        ge=0,
        description="Cache TTL for preview data in seconds (0 = no caching)",
    )
    schema_cache_ttl_seconds: int = Field(
        default=3600,
        ge=0,
        description="Cache TTL for schema data in seconds (0 = no caching)",
    )

    def capabilities(self) -> t.Set[DatasetStoreCapabilities]:
        """Get the set of capabilities this dataset store supports"""
        return self._SUPPORTED_CAPABILITIES - self.disable_capabilities

    def permission(self, teams: t.Optional[t.AbstractSet[str]], table: t.Optional[str] = None) -> Permission:
        """What `teams` may do with `table`, or with the store's tables in general when `table` is None.

        `teams=None` means unrestricted (superadmin).
        """
        if teams is None or self.access is None:
            return Permission.EDIT
        best = Permission.NONE
        for rule in self.access:
            if teams.isdisjoint(rule.teams):
                continue
            if table is None or any(fnmatchcase(table, p) for p in rule.tables):
                best = max(best, Permission.EDIT if rule.permission == "edit" else Permission.READ)
        return best

    async def get_dataset(self, table_name: str) -> Dataset:
        """The table as a `Dataset`, so it can be named in a run or sent to a worker."""
        raise NotImplementedError(f"{type(self).__name__} cannot hand out a Dataset")

    @property
    def cache(self):
        """Lazy-loaded cache to avoid circular imports"""
        if self._cache is None:
            from dsp_decikit.settings import settings

            self._cache = settings.cache.create()
        return self._cache

    @abstractmethod
    async def list_tables(
        self, page: int = 1, page_size: int = 100
    ) -> PaginatedResponse:
        """
        List all available tables in the dataset_store with pagination

        Args:
            page: Page number (1-based)
            page_size: Number of tables per page

        Returns:
            PaginatedResponse with table names
        """
        pass

    @abstractmethod
    async def search_tables(
        self, query: str, page: int = 1, page_size: int = 100
    ) -> PaginatedResponse:
        """
        Search for tables matching the query string

        Args:
            query: Search query string
            page: Page number (1-based)
            page_size: Number of tables per page

        Returns:
            PaginatedResponse with matching table names
        """
        pass

    @abstractmethod
    async def to_lazyframe(self, table_name: str) -> pl.LazyFrame:
        """
        Get a Polars LazyFrame view of the specified table

        Args:
            table_name: Name of the table to load

        Returns:
            Polars LazyFrame for the table
        """
        pass

    @abstractmethod
    async def get_columns(self, table_name: str) -> PolarsSchema:
        """
        Get the column names and types for a table as a PolarsSchema

        Args:
            table_name: Name of the table

        Returns:
            PolarsSchema with column information
        """
        pass

    @abstractmethod
    async def get_table_info(self, table_name: str) -> TableInfo:
        """
        Get metadata information about a table

        Args:
            table_name: Name of the table

        Returns:
            TableInfo with metadata
        """
        pass


class DatasetStoreError(Exception):
    """Base exception for dataset store operations"""

    pass


class TableNotFoundError(DatasetStoreError):
    """Raised when a requested table is not found"""

    pass


class DatasetStoreNotFoundError(DatasetStoreError):
    """Raised when a requested dataset_store is not found or configured"""

    pass


class AccessDeniedError(DatasetStoreError):
    """Raised when the user can see a table or store but lacks the permission the action needs"""

    pass


class ConnectionError(DatasetStoreError):
    """Raised when connection to dataset store fails"""

    pass
