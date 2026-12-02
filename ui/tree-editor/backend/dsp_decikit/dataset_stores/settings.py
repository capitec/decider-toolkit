import typing as t
from typing import Annotated
from pydantic import Field, BaseModel, BeforeValidator, model_validator
from .store_registry import TDatasetStores
from .core import DatasetStoreCapabilities


class DatasetStoresSettings(BaseModel):
    """Configuration for all dataset stores"""

    # Dictionary of named dataset store configurations
    sources: t.Dict[str, TDatasetStores] = Field(
        default_factory=dict, description="Named dataset store configurations"
    )

    # Global settings
    default_page_size: int = Field(
        default=50, description="Default page size for listings"
    )
    max_page_size: int = Field(
        default=500, description="Maximum page size for listings"
    )
    cache_ttl_seconds: int = Field(
        default=300, description="Cache TTL for dataset store metadata"
    )

    @model_validator(mode="after")
    def _name_the_stores(self) -> "DatasetStoresSettings":
        for name, store in self.sources.items():
            store._name = name
        return self

    def get_enabled_dataset_stores(
        self,
    ) -> t.Dict[
        str,
        TDatasetStores,
    ]:
        """Get only enabled dataset stores"""
        return {**self.sources}

    def get_dataset_stores_by_capability(
        self, capability: DatasetStoreCapabilities
    ) -> t.Dict[
        str,
        TDatasetStores,
    ]:
        """Get dataset stores that support a specific capability"""
        enabled = self.get_enabled_dataset_stores()
        return {
            name: config
            for name, config in enabled.items()
            if capability in config.capabilities()
        }
