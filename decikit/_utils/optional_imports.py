import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from decikit.exceptions import DecikitMissingDependencyError

# import name -> decikit extra that provides it, so a caller doesn't have to name the extra
_EXTRAS: dict[str, str] = {
    "uvicorn": "serve-starlette",
    "starlette": "serve-starlette",
    "sanic": "serve-sanic",
    "IPython": "notebook",
    "altair": "experiments",
    "markdown_it": "experiments",
    "yaml": "yaml",
    "fastmcp": "mcp",
    "z3": "prove",
    "pandas": "pandas",
    "ortools": "binning",
}


@contextmanager
def wrap_import_errors(optional_source: str | None = None):
    # Only a missing module: an ImportError from inside an installed package is a real bug.
    try:
        yield
    except ModuleNotFoundError as e:
        name = (e.name or "").split(".")[0]
        extra = optional_source or _EXTRAS.get(name)
        if extra is None:
            raise
        raise DecikitMissingDependencyError(name, extra) from e


def read_document(path: Path) -> Any:
    # A `.yaml`/`.yml` file as YAML (an optional dependency), any other as JSON, as `Bins.save` writes them.
    text = path.read_text()
    if path.suffix not in (".yaml", ".yml"):
        return json.loads(text)
    with wrap_import_errors("yaml"):
        import yaml
    return yaml.safe_load(text)
