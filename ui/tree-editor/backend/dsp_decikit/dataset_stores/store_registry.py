import typing as t
from pydantic import BeforeValidator
from decikit.pipeline.registry import ref
from .core import DatasetStore

# Built-ins load on first use; installed packages can add types via the `decikit.dataset_stores` entry point.
DatasetStore.lazy(
    {
        "s3": "dsp_decikit.dataset_stores.s3",
        "local": "dsp_decikit.dataset_stores.local",
        "query": "dsp_decikit.dataset_stores.query_store",
    }
)


def _provider_alias(value: t.Any) -> t.Any:
    """Existing configs name the tag `provider`; the registry calls it `type`."""
    if isinstance(value, dict) and "provider" in value and "type" not in value:
        value = {**value, "type": value["provider"]}
        del value["provider"]
    return value


TDatasetStores = t.Annotated[ref(DatasetStore), BeforeValidator(_provider_alias)]
