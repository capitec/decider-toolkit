import typing as t
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, ForeignKey, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID, TIMESTAMP
from sqlmodel import SQLModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


class DatasetQuery(SQLModel, table=True):
    """A saved query that a query dataset store offers as a table; `store` is the store's configured name."""

    __tablename__ = "dataset_queries"
    __table_args__ = (
        UniqueConstraint("store", "name", name="uq_dataset_query_store_name"),
        {"schema": "app_schema"},
    )

    id: t.Optional[uuid.UUID] = Field(default_factory=uuid.uuid4, sa_column=Column(UUID, primary_key=True))
    store: str = Field(sa_column=Column(Text, nullable=False))
    name: str = Field(sa_column=Column(Text, nullable=False))
    sql: str = Field(sa_column=Column(Text, nullable=False))
    row_limit: int
    created_by: t.Optional[uuid.UUID] = Field(
        default=None, sa_column=Column(UUID, ForeignKey("app_schema.users.id"), nullable=True)
    )
    created_at: datetime = Field(default_factory=_now, sa_column=Column(TIMESTAMP(timezone=True)))
    updated_at: datetime = Field(default_factory=_now, sa_column=Column(TIMESTAMP(timezone=True)))
