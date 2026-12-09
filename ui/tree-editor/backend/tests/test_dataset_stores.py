import asyncio
import datetime

import polars as pl
import pytest

from dsp_decikit.dataset_stores.local import LocalStore
from dsp_decikit.dataset_stores.settings import DatasetStoresSettings
from dsp_decikit.dataset_stores.s3 import S3Store


def _local(tmp_path):
    (tmp_path / "loans").mkdir()
    pl.DataFrame({"a": [1, 2]}).write_parquet(tmp_path / "loans" / "data_chunk_0.parquet")
    return LocalStore(directory_path=str(tmp_path))


def test_provider_is_still_accepted_as_the_type_tag(tmp_path):
    settings = DatasetStoresSettings.model_validate(
        {"sources": {"a": {"provider": "local", "directory_path": str(tmp_path)}}}
    )
    assert isinstance(settings.sources["a"], LocalStore)


def test_local_store_hands_out_a_dataset_that_reads_the_table(tmp_path):
    dataset = asyncio.run(_local(tmp_path).get_dataset("loans"))
    assert dataset.scan().collect()["a"].to_list() == [1, 2]


def test_s3_store_hands_out_a_dataset_that_carries_its_own_credentials():
    store = S3Store(s3_path="s3://bucket/prefix", auth={"method": "static", "aws_access_key_id": {"env": "K"},
                                                         "aws_secret_access_key": {"env": "S"}})
    dataset = asyncio.run(store.get_dataset("loans"))
    assert dataset.path == "s3://bucket/prefix/loans"
    assert dataset.storage.auth == store.auth


def test_manager_hands_out_a_fresh_store_per_lookup(tmp_path):
    from dsp_decikit.dataset_stores import DatasetStoreManager
    from dsp_decikit.dataset_stores.core import DatasetStoreNotFoundError

    settings = DatasetStoresSettings.model_validate({"sources": {"a": {"type": "local", "directory_path": str(tmp_path)}}})
    manager = DatasetStoreManager(settings)
    assert manager.get_dataset_store("a") is not manager.get_dataset_store("a")
    with pytest.raises(DatasetStoreNotFoundError):
        manager.get_dataset_store("missing")


@pytest.mark.parametrize("name", ["..", "../x", "loans/..", "/etc"])
def test_local_store_refuses_table_names_outside_its_directory(tmp_path, name):
    from dsp_decikit.dataset_stores.core import TableNotFoundError

    store = _local(tmp_path)
    with pytest.raises(TableNotFoundError):
        asyncio.run(store.get_dataset(name))
    with pytest.raises(TableNotFoundError):
        asyncio.run(store.to_lazyframe(name))


def _guarded_manager(tmp_path, teams):
    from dsp_decikit.dataset_stores import DatasetStoreManager

    for t in ("risk_a", "risk_b", "hr_a"):
        (tmp_path / t).mkdir()
    (tmp_path / "src" / "t").mkdir(parents=True)
    access = [{"teams": ["risk"], "tables": ["risk_*"], "permission": "edit"},
              {"teams": ["viewers"], "permission": "read"}]
    settings = DatasetStoresSettings.model_validate(
        {"sources": {"a": {"type": "local", "directory_path": str(tmp_path), "access": access}}})
    return DatasetStoreManager(settings, frozenset(teams))


def test_team_only_lists_tables_its_rules_match(tmp_path):
    import asyncio

    tables = asyncio.run(_guarded_manager(tmp_path, ["risk"]).get_dataset_store_tables("a"))
    assert tables.tables == ["risk_a", "risk_b"] and tables.pagination.total_count == 2


def test_team_without_a_rule_cannot_see_the_store(tmp_path):
    from dsp_decikit.dataset_stores.core import DatasetStoreNotFoundError

    manager = _guarded_manager(tmp_path, ["other"])
    assert manager.list_dataset_stores().dataset_stores == []
    with pytest.raises(DatasetStoreNotFoundError):
        manager.get_dataset_store("a")


def test_read_only_team_can_read_but_not_write(tmp_path):
    from dsp_decikit.dataset_stores.core import AccessDeniedError, Permission

    manager = _guarded_manager(tmp_path, ["viewers"])
    manager.check("a", "hr_a")
    with pytest.raises(AccessDeniedError):
        manager.check("a", "hr_a", Permission.EDIT)


def test_edit_rule_is_limited_to_its_table_pattern(tmp_path):
    from dsp_decikit.dataset_stores.core import Permission, TableNotFoundError

    manager = _guarded_manager(tmp_path, ["risk"])
    manager.check("a", "risk_new", Permission.EDIT)
    with pytest.raises(TableNotFoundError):
        manager.check("a", "hr_a")


@pytest.mark.parametrize("sql", [
    "select * from read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet/**/('/etc/x')",
    "SELECT * FROM \"read_parquet\"('/etc/x')",
    "SELECT * FROM READ_PARQUET --c\n ('/etc/x')",
    "select * from 'x.csv'",
    "select * from t, read_csv('/x')",
    "select * from t join (select * from read_csv('/x')) q on 1=1",
    "with c as (select * from read_csv('/x')) select * from c",
    "select * from t where a in (select a from read_csv('/x'))",
    "select * from t union select * from read_csv('/x')",
    "select * from other",
    "select * from main.t",
    "select * from unnest([1])",
    "select * from t, lateral read_csv('/x')",
    "drop table t",
    "select 1; select * from t",
    "select * from (with \"x.csv\" as (select 1 as a) select * from \"x.csv\") q, 'x.csv'",
    "with c as (select * from 'x.csv'), \"x.csv\" as (select 1 as a) select * from c",
    "with e as (select 1 as a) select * from e'x.csv'",
])
def test_restricted_users_can_only_query_the_source_table(tmp_path, sql):
    from dsp_decikit.dataset_stores.core import AccessDeniedError

    with pytest.raises(AccessDeniedError):
        _guarded_manager(tmp_path, ["risk"]).check_sql(sql, "t")


@pytest.mark.parametrize("sql", [
    "select * from t",
    'SELECT "a" FROM "t" AS x WHERE a IN (SELECT a FROM t)',
    "with c as (select * from t) select * from c union all select * from t",
    "select 1",
])
def test_restricted_users_may_query_the_source_table(tmp_path, sql):
    _guarded_manager(tmp_path, ["risk"]).check_sql(sql, "t")


def test_unrestricted_users_may_read_files_in_sql(tmp_path):
    from dsp_decikit.dataset_stores import DatasetStoreManager

    DatasetStoreManager(DatasetStoresSettings.model_validate({"sources": {}})).check_sql("select * from read_csv('/x')", "t")


def test_a_dataset_is_only_handed_out_for_tables_the_user_can_read(tmp_path):
    from dsp_decikit.dataset_stores.core import TableNotFoundError

    manager = _guarded_manager(tmp_path, ["risk"])
    assert asyncio.run(manager.get_dataset("a", "risk_a")).path.endswith("risk_a")
    with pytest.raises(TableNotFoundError):
        asyncio.run(manager.get_dataset("a", "hr_a"))
    with pytest.raises(TableNotFoundError):
        asyncio.run(manager.get_dataset("a", "risk_a/../hr_a"))


def test_static_credentials_are_read_from_the_environment_when_the_storage_is_used(monkeypatch):
    from dsp_decikit.dataset_stores.datasets import S3Storage

    monkeypatch.setenv("K", "key")
    monkeypatch.setenv("S", "secret")
    storage = S3Storage(auth={"method": "static", "aws_access_key_id": {"env": "K"},
                              "aws_secret_access_key": {"env": "S"}}, endpoint_url="http://minio:9000", use_ssl=False)
    options = storage.options()
    assert (options["aws_access_key_id"], options["aws_secret_access_key"]) == ("key", "secret")
    assert options["aws_endpoint_url"] == "http://minio:9000" and options["aws_allow_http"] == "true"


def _create_view(tmp_path, monkeypatch, view_name):
    import uuid

    import polars as pl
    from fastapi.testclient import TestClient

    from dsp_decikit.api.v1.dataset_stores.dataset_stores import get_dataset_store_manager
    from dsp_decikit.asgi import app
    from dsp_decikit.auth.authorization import get_current_user_session
    from dsp_decikit.auth.models import SessionInfo
    from dsp_decikit.dataset_stores import DatasetStoreManager

    async def preview_sql_query(self, source_table_name, sql_query, limit):
        return pl.DataFrame({"balance": [0]})

    monkeypatch.setattr(LocalStore, "preview_sql_query", preview_sql_query, raising=False)
    (tmp_path / "ledger").mkdir()
    pl.DataFrame({"balance": [100]}).write_parquet(tmp_path / "ledger" / "data.parquet")
    (tmp_path / "src" / "t").mkdir(parents=True)
    access = [{"teams": ["risk"], "tables": ["risk_*"], "permission": "edit"}]
    settings = DatasetStoresSettings.model_validate({"sources": {
        "src": {"type": "local", "directory_path": str(tmp_path / "src"), "access": [{"teams": ["risk"], "permission": "read"}]},
        "dst": {"type": "local", "directory_path": str(tmp_path), "access": access},
    }})
    app.dependency_overrides[get_current_user_session] = lambda: SessionInfo(user_id=uuid.uuid4())
    app.dependency_overrides[get_dataset_store_manager] = lambda: DatasetStoreManager(settings, frozenset({"risk"}))
    try:
        form = {"source_dataset_store": "src", "dest_dataset_store": "dst", "source_table": "t",
                "sql_query": "select * from t", "view_name": view_name}
        response = TestClient(app).post("/api/v1/dataset-stores/create-view", data=form)
    finally:
        app.dependency_overrides.clear()
    return response, pl.read_parquet(tmp_path / "ledger" / "data.parquet")["balance"].to_list()


@pytest.mark.parametrize("view_name", ["risk_x/../../ledger", "risk_x/../ledger", "risk_..\\ledger", "risk_x/y"])
def test_create_view_refuses_names_with_path_parts(tmp_path, monkeypatch, view_name):
    response, balance = _create_view(tmp_path, monkeypatch, view_name)
    assert response.status_code == 400
    assert balance == [100]


def test_create_view_writes_the_table_it_checked(tmp_path, monkeypatch):
    response, _ = _create_view(tmp_path, monkeypatch, "risk_view")
    assert response.status_code == 200 and response.json()["table_name"] == "risk_view"
    assert (tmp_path / "risk_view" / "data.parquet").exists()


class _DictCache:
    def __init__(self):
        self.data = {}

    async def get(self, key):
        return self.data[key]

    async def put(self, key, value, expire_seconds=None):
        self.data[key] = value


def _preview_manager(tmp_path, **options):
    from dsp_decikit.dataset_stores import DatasetStoreManager

    (tmp_path / "t").mkdir()
    pl.DataFrame({"a": list(range(300))}).write_parquet(tmp_path / "t" / "data.parquet")
    settings = DatasetStoresSettings.model_validate(
        {"sources": {"a": {"type": "local", "directory_path": str(tmp_path), **options}}})
    return DatasetStoreManager(settings)


@pytest.mark.parametrize("limit, rows", [(5, 5), (100, 100), (500, 100)])
def test_preview_returns_the_requested_rows_up_to_the_store_maximum(tmp_path, limit, rows):
    manager = _preview_manager(tmp_path, cache_ttl_seconds=0, max_preview_rows=100)
    response = asyncio.run(manager.preview_table_data("a", "t", limit=limit))
    assert response.data.row_count == rows and response.limit == rows


def test_cached_previews_are_kept_per_limit(tmp_path):
    manager = _preview_manager(tmp_path, cache_ttl_seconds=60)
    manager._cache = _DictCache()
    five = asyncio.run(manager.preview_table_data("a", "t", limit=5))
    ten = asyncio.run(manager.preview_table_data("a", "t", limit=10))
    assert (five.data.row_count, ten.data.row_count) == (5, 10)
    assert asyncio.run(manager.preview_table_data("a", "t", limit=5)).data.row_count == 5


def test_a_storage_assumes_its_role_once_and_reuses_the_credentials(monkeypatch):
    from dsp_decikit.dataset_stores import datasets

    calls = []

    class Sts:
        def assume_role(self, **kwargs):
            calls.append(kwargs)
            expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)
            return {"Credentials": {"AccessKeyId": "k", "SecretAccessKey": "s", "SessionToken": "t", "Expiration": expires}}

    monkeypatch.setattr(datasets.boto3.Session, "client", lambda self, name, **kw: Sts() if name == "sts" else None)
    storage = datasets.S3Storage(auth={"method": "assume_role", "role_arn": "arn:aws:iam::1:role/r"})
    assert storage.options()["aws_session_token"] == storage.options()["aws_session_token"] == "t"
    assert len(calls) == 1
