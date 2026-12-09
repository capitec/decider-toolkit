"""The compiled Arrow import layer: vendored nanoarrow behind a small C shim."""
from decikit.pipeline._engine.boundary._arrow.doctor import diagnose

__all__ = ["diagnose"]
