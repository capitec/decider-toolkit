"""dataset_queries

Revision ID: b1c7d2e4f5a6
Revises: 633e3c45d4e8
Create Date: 2026-10-26 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from dsp_decikit.settings import settings

# revision identifiers, used by Alembic.
revision: str = "b1c7d2e4f5a6"
down_revision: Union[str, Sequence[str], None] = "633e3c45d4e8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    schema = settings.db.pg_schema
    op.create_table(
        "dataset_queries",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("store", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("sql", sa.Text(), nullable=False),
        sa.Column("row_limit", sa.Integer(), nullable=False),
        sa.Column("created_by", sa.UUID(), nullable=True),
        sa.Column("created_at", postgresql.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("updated_at", postgresql.TIMESTAMP(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["created_by"], [f"{schema}.users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("store", "name", name="uq_dataset_query_store_name"),
        schema=schema,
    )


def downgrade() -> None:
    op.drop_table("dataset_queries", schema=settings.db.pg_schema)
