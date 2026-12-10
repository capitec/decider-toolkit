"""Parquet folders a store hands out, and the S3 credentials they carry so a worker can read them."""
import os
import typing as t

import boto3
import polars as pl
from botocore.credentials import DeferredRefreshableCredentials
from botocore.exceptions import NoCredentialsError
from botocore.session import get_session
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

__all__ = [
    "AWSAuth",
    "AssumeRoleAWSAuth",
    "Dataset",
    "DefaultAWSAuth",
    "EnvRef",
    "FolderDataset",
    "S3Storage",
    "StaticAWSAuth",
]


class EnvRef(BaseModel):
    """A value read from the environment of the machine that reads the data, so documents never hold it."""

    model_config = ConfigDict(extra="forbid")
    env: str


Secret = t.Union[str, EnvRef]


def _value(v: t.Optional[Secret]) -> t.Optional[str]:
    return os.environ[v.env] if isinstance(v, EnvRef) else v


class DefaultAWSAuth(BaseModel):
    """The AWS credential chain (environment, profile, instance role)."""

    model_config = ConfigDict(extra="forbid")
    method: t.Literal["default"] = "default"

    def session(self) -> boto3.Session:
        return boto3.Session()


class StaticAWSAuth(BaseModel):
    """A fixed access key; give each value as a string or `{"env": "NAME"}`."""

    model_config = ConfigDict(extra="forbid")
    method: t.Literal["static"] = "static"
    aws_access_key_id: Secret
    aws_secret_access_key: Secret
    aws_session_token: t.Optional[Secret] = None

    def session(self) -> boto3.Session:
        return boto3.Session(
            aws_access_key_id=_value(self.aws_access_key_id),
            aws_secret_access_key=_value(self.aws_secret_access_key),
            aws_session_token=_value(self.aws_session_token),
        )


class AssumeRoleAWSAuth(BaseModel):
    """Assume `role_arn` with the default credentials; the role's credentials are renewed before they expire."""

    model_config = ConfigDict(extra="forbid")
    method: t.Literal["assume_role"] = "assume_role"
    role_arn: str
    session_name: str = "dsp-decikit"

    def session(self) -> boto3.Session:
        sts = boto3.Session().client("sts")

        def refresh() -> dict:
            c = sts.assume_role(RoleArn=self.role_arn, RoleSessionName=self.session_name)["Credentials"]
            return {
                "access_key": c["AccessKeyId"],
                "secret_key": c["SecretAccessKey"],
                "token": c["SessionToken"],
                "expiry_time": c["Expiration"].isoformat(),
            }

        botocore_session = get_session()
        botocore_session._credentials = DeferredRefreshableCredentials(refresh, "assume-role")
        return boto3.Session(botocore_session=botocore_session)


AWSAuth = t.Annotated[
    t.Union[DefaultAWSAuth, StaticAWSAuth, AssumeRoleAWSAuth], Field(discriminator="method")
]


class S3Storage(BaseModel):
    """What it takes to reach an S3 (or S3-compatible) bucket."""

    model_config = ConfigDict(extra="forbid")
    auth: AWSAuth = Field(default_factory=DefaultAWSAuth)
    endpoint_url: t.Optional[str] = None
    use_ssl: bool = True
    _session: t.Optional[boto3.Session] = PrivateAttr(default=None)

    def session(self) -> boto3.Session:
        # One session per storage, so assumed-role credentials are reused until they near expiry.
        if self._session is None:
            self._session = self.auth.session()
        return self._session

    def options(self) -> dict:
        """The credentials as polars `storage_options`; raises botocore's `NoCredentialsError` when there are none."""
        session = self.session()
        credentials = session.get_credentials()
        if credentials is None:
            raise NoCredentialsError()
        frozen = credentials.get_frozen_credentials()
        opts = {"aws_access_key_id": frozen.access_key, "aws_secret_access_key": frozen.secret_key}
        if frozen.token:
            opts["aws_session_token"] = frozen.token
        if session.region_name:
            opts["aws_region"] = session.region_name
        if self.endpoint_url:
            opts["aws_endpoint_url"] = self.endpoint_url
        if not self.use_ssl:
            opts["aws_allow_http"] = "true"
        return opts


class Dataset(BaseModel):
    """One dataset: where it lives and how to read it."""

    model_config = ConfigDict(extra="forbid")

    def scan(self) -> pl.LazyFrame:
        raise NotImplementedError


class FolderDataset(Dataset):
    """A folder of parquet part files, local or on S3; `storage` is needed for S3 paths."""

    path: str
    format: t.Literal["parquet"] = "parquet"
    storage: t.Optional[S3Storage] = None

    def scan(self) -> pl.LazyFrame:
        options = self.storage.options() if self.storage and self.path.startswith("s3://") else None
        return pl.scan_parquet(f"{self.path}/**/*.parquet", hive_partitioning=True, storage_options=options)
