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


def test_sql_file_readers_are_refused_for_restricted_users(tmp_path):
    from dsp_decikit.dataset_stores.core import AccessDeniedError

    with pytest.raises(AccessDeniedError):
        _guarded_manager(tmp_path, ["risk"]).check_sql("select * from read_csv('/etc/passwd')")


def test_a_dataset_is_only_handed_out_for_tables_the_user_can_read(tmp_path):
    from dsp_decikit.dataset_stores.core import TableNotFoundError

    manager = _guarded_manager(tmp_path, ["risk"])
    assert asyncio.run(manager.get_dataset("a", "risk_a")).path.endswith("risk_a")
    with pytest.raises(TableNotFoundError):
        asyncio.run(manager.get_dataset("a", "hr_a"))


def test_static_credentials_are_read_from_the_environment_when_the_storage_is_used(monkeypatch):
    from dsp_decikit.dataset_stores.datasets import S3Storage

    monkeypatch.setenv("K", "key")
    monkeypatch.setenv("S", "secret")
    storage = S3Storage(auth={"method": "static", "aws_access_key_id": {"env": "K"},
                              "aws_secret_access_key": {"env": "S"}}, endpoint_url="http://minio:9000", use_ssl=False)
    options = storage.options()
    assert (options["aws_access_key_id"], options["aws_secret_access_key"]) == ("key", "secret")
    assert options["aws_endpoint_url"] == "http://minio:9000" and options["aws_allow_http"] == "true"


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
