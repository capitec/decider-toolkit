import hashlib
import json
import typing as t
import uuid
from abc import abstractmethod
from datetime import datetime, timezone

import sqlglot
from botocore.exceptions import ClientError
from pydantic import ConfigDict, Field
from sqlglot import exp

from decikit.pipeline.registry import BaseRegistryModule
from dsp_decikit.datasets import FolderDataset, S3Storage

from .core import DatasetStoreError


class InvalidQueryError(DatasetStoreError):
    """The query is not a single read-only SELECT, or its limit is out of range"""


def limited(sql: str, limit: int, max_rows: int) -> str:
    """`sql` as a single read-only SELECT wrapped so it can never return more than `limit` rows."""
    if not 1 <= limit <= max_rows:
        raise InvalidQueryError(f"The row limit must be between 1 and {max_rows}")
    if "$$" in sql:
        raise InvalidQueryError("'$$' is not allowed in a query")
    try:
        statements = sqlglot.parse(sql, read="redshift")
    except sqlglot.errors.SqlglotError as e:
        raise InvalidQueryError(f"Could not parse the query: {e}") from e
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise InvalidQueryError("Only a single SELECT statement is allowed")
    tree = statements[0]
    # SELECT ... INTO creates a table
    if tree.find(exp.Into):
        raise InvalidQueryError("SELECT INTO is not allowed")
    # Regenerated from the parse tree, so what runs is exactly what was checked.
    return f"SELECT * FROM ({tree.sql(dialect='redshift')}) AS q LIMIT {limit}"


class QueryEngine(BaseRegistryModule, root=True, group="query_engines"):
    """Runs a saved query against a warehouse and hands back the result as a `Dataset`."""

    model_config = ConfigDict(extra="forbid")
    max_rows: int = Field(default=1_000_000, ge=1, description="Hard cap on the row limit of any query")
    cache_ttl_minutes: int = Field(default=60, ge=0, description="How long a result is reused (0 = never)")

    def check(self, sql: str, limit: int) -> None:
        limited(sql, limit, self.max_rows)

    @abstractmethod
    def run(self, sql: str, limit: int, refresh: bool = False) -> FolderDataset:
        """The result of `sql`; `refresh` skips any cached result. Blocks until the data is ready."""


class UnloadingEngine(QueryEngine):
    """An engine that unloads results as parquet under `cache_path` and reuses them for `cache_ttl_minutes`.

    Each unload goes to its own folder and `meta.json` is rewritten only once it is complete, so a reader never sees
    a half-written result and a refresh never disturbs a reader. Two simultaneous misses may both unload; the last
    to finish wins. Delete old run folders with a lifecycle rule on the bucket.
    """

    cache_path: str = Field(description="s3://bucket/prefix where results are kept")
    storage: S3Storage = Field(default_factory=S3Storage)

    @abstractmethod
    def _unload(self, sql: str, target: str) -> None:
        """Write the rows of the SELECT `sql` to `target` (an s3:// folder) as parquet, and return when done."""

    def _identity(self) -> str:
        """What else the same SQL's result depends on (database, workgroup...); part of the cache key."""
        return ""

    def _s3(self) -> t.Any:
        return self.storage.session().client("s3", endpoint_url=self.storage.endpoint_url)

    def run(self, sql: str, limit: int, refresh: bool = False) -> FolderDataset:
        safe = limited(sql, limit, self.max_rows)
        digest = hashlib.sha256("\n".join((self._identity(), safe)).encode()).hexdigest()
        base = f"{self.cache_path.rstrip('/')}/{digest}"
        bucket, _, key = base.removeprefix("s3://").partition("/")
        s3 = self._s3()
        run_id = None if refresh else self._fresh_run(s3, bucket, f"{key}/meta.json")
        if run_id is None:
            run_id = uuid.uuid4().hex
            self._unload(safe, f"{base}/{run_id}/data/")
            s3.put_object(Bucket=bucket, Key=f"{key}/meta.json", Body=json.dumps({"run": run_id, "sql": safe}).encode())
        return FolderDataset(path=f"{base}/{run_id}/data", format="parquet", storage=self.storage.model_copy())

    def _fresh_run(self, s3: t.Any, bucket: str, meta_key: str) -> t.Optional[str]:
        try:
            got = s3.get_object(Bucket=bucket, Key=meta_key)
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise
        age = datetime.now(timezone.utc) - got["LastModified"]
        if age.total_seconds() >= self.cache_ttl_minutes * 60:
            return None
        return json.loads(got["Body"].read())["run"]
