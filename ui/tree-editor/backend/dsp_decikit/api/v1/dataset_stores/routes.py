from fastapi import APIRouter

TAGS = [{"name": "dataset_stores", "description": "Dataset store discovery and management"}]

router = APIRouter(prefix="/dataset-stores", tags=["dataset_stores"])

__all__ = ["router", "TAGS"]
