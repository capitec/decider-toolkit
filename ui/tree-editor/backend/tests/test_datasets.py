"""The datasets package stands alone: these tests import it and nothing else of the backend."""
import datetime

import pytest
from botocore.exceptions import NoCredentialsError

from dsp_decikit import datasets


def test_static_credentials_are_read_from_the_environment_when_the_storage_is_used(monkeypatch):
    monkeypatch.setenv("K", "key")
    monkeypatch.setenv("S", "secret")
    storage = datasets.S3Storage(auth={"method": "static", "aws_access_key_id": {"env": "K"},
                              "aws_secret_access_key": {"env": "S"}}, endpoint_url="http://minio:9000", use_ssl=False)
    options = storage.options()
    assert (options["aws_access_key_id"], options["aws_secret_access_key"]) == ("key", "secret")
    assert options["aws_endpoint_url"] == "http://minio:9000" and options["aws_allow_http"] == "true"


def test_a_storage_assumes_its_role_once_and_reuses_the_credentials(monkeypatch):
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


def test_a_storage_without_credentials_raises_no_credentials_error(monkeypatch):
    monkeypatch.setattr(datasets.boto3.Session, "get_credentials", lambda self: None)
    with pytest.raises(NoCredentialsError):
        datasets.S3Storage().options()


def test_a_dataset_module_imports_nothing_from_the_rest_of_the_backend():
    import ast
    import pathlib

    imported = []
    for path in pathlib.Path(datasets.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text())
        imported += ["." * n.level + (n.module or "") for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    # `.x` stays inside the package; `..x` and `dsp_decikit.x` reach the rest of the backend.
    assert not [m for m in imported if m.startswith(("..", "dsp_decikit")) and not m.startswith("dsp_decikit.datasets")]
