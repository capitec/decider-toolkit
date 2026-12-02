import io
import typing as t
import json
from datetime import datetime, timedelta, timezone

import polars as pl
import pytest
from botocore.exceptions import ClientError

from dsp_decikit.dataset_stores.query_engine import InvalidQueryError, UnloadingEngine, limited
from dsp_decikit.dataset_stores.settings import DatasetStoresSettings


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM t",
        "SELECT 1; DROP TABLE t",
        "SELECT * INTO new_t FROM t",
        "CREATE TABLE x AS SELECT 1",
        "SELECT $$ x $$",
        "SELECT FROM WHERE (",
    ],
)
def test_only_a_single_read_only_select_is_allowed(sql):
    with pytest.raises(InvalidQueryError):
        limited(sql, 10, 100)


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_the_limit_must_be_within_the_cap(limit):
    with pytest.raises(InvalidQueryError):
        limited("SELECT 1", limit, 100)


def test_the_query_is_wrapped_so_its_own_limit_cannot_exceed_ours():
    out = limited("SELECT a FROM t LIMIT 999999 -- hi", 10, 100)
    assert out.endswith(") AS q LIMIT 10") and "--" not in out
    assert limited("WITH c AS (SELECT 1 AS a) SELECT a FROM c", 5, 100).endswith("LIMIT 5")


class FakeS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = (Body, datetime.now(timezone.utc))

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        body, modified = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(body), "LastModified": modified}

    def age(self, minutes):
        self.objects = {k: (b, m - timedelta(minutes=minutes)) for k, (b, m) in self.objects.items()}


class FakeEngine(UnloadingEngine):
    type: t.Literal["fake"] = "fake"
    unloads: list = []

    def _unload(self, sql, target):
        self.unloads.append((sql, target))

    _fake_s3 = FakeS3()

    def _s3(self):
        return self._fake_s3


def _engine(**kw):
    e = FakeEngine(cache_path="s3://b/cache", **kw)
    object.__setattr__(e, "unloads", [])
    object.__setattr__(e, "_fake_s3", FakeS3())
    return e


def test_a_result_is_reused_until_it_is_older_than_the_ttl():
    e = _engine(cache_ttl_minutes=60)
    first = e.run("SELECT 1", 10)
    assert e.run("SELECT 1", 10).path == first.path
    assert len(e.unloads) == 1 and first.path.startswith("s3://b/cache/") and first.path.endswith("/data")

    e._fake_s3.age(61)
    assert e.run("SELECT 1", 10).path != first.path
    assert len(e.unloads) == 2


def test_refresh_unloads_again_and_other_queries_are_cached_apart():
    e = _engine()
    a = e.run("SELECT 1", 10)
    assert e.run("SELECT 1", 10, refresh=True).path != a.path
    e.run("SELECT 1", 11)
    e.run("SELECT 2", 10)
    assert len(e.unloads) == 4


def test_the_unloaded_sql_is_the_limited_one():
    e = _engine()
    e.run("SELECT a FROM t", 7)
    assert e.unloads[0][0] == "SELECT * FROM (SELECT a FROM t) AS q LIMIT 7"


def test_ttl_zero_never_reuses():
    e = _engine(cache_ttl_minutes=0)
    e.run("SELECT 1", 10)
    e.run("SELECT 1", 10)
    assert len(e.unloads) == 2


def test_a_query_store_is_named_by_its_settings_key_and_registered_as_type_query():
    settings = DatasetStoresSettings.model_validate(
        {"sources": {"wh": {"type": "query", "engine": {"type": "fake", "cache_path": "s3://b/c"}}}}
    )
    store = settings.sources["wh"]
    assert store._name == "wh" and store.model_copy()._name == "wh"
    assert "query" in {c.value for c in store.capabilities()}


def test_a_query_store_hands_out_the_unloaded_result_as_a_dataset():
    import asyncio
    from types import SimpleNamespace

    settings = DatasetStoresSettings.model_validate(
        {"sources": {"wh": {"type": "query", "engine": {"type": "fake", "cache_path": "s3://b/c"}}}}
    )
    store = settings.sources["wh"]
    object.__setattr__(store.engine, "unloads", [])
    object.__setattr__(store.engine, "_fake_s3", FakeS3())

    async def row(name):
        return SimpleNamespace(sql="SELECT 1", row_limit=5)

    store._row = row
    dataset = asyncio.run(store.get_dataset("q"))
    assert dataset.path.startswith("s3://b/c/") and store.engine.unloads[0][0].endswith("LIMIT 5")
