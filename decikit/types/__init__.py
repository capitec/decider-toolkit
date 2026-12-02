"""The value types: what a step declares, how pipelines carry it, and what a debugger shows.

A type has up to three facets: a Python value (`Decimal`, `Text`), a compiled form for numba
(its `_numba.py` and `_operators.py`), and display metadata (`Percent`, `Duration`).

    from decikit.types import Currency, Text, decimal
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decikit.types.decimal import Currency, Decimal
    from decikit.types.measures import Duration, FieldMetadata, Percent
    from decikit.types.nested import Columnar, Struct
    from decikit.types.text import Text

# name -> module that defines it; resolved on first use because `decimal` imports numba, which `import decikit` must not
_EXPORTS = {
    "Text": "decikit.types.text",
    "Columnar": "decikit.types.nested", "Struct": "decikit.types.nested",
    "Decimal": "decikit.types.decimal", "Currency": "decikit.types.decimal",
    "Percent": "decikit.types.measures", "Duration": "decikit.types.measures", "FieldMetadata": "decikit.types.measures",
}
__all__ = list(_EXPORTS)


def __dir__() -> list[str]:
    return sorted(__all__)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'decikit.types' has no attribute {name!r}")
