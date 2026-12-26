"""Dicts and lists as polars columns: records whose lists mix ints and floats, and outputs no type describes."""
from __future__ import annotations

import decimal
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from decikit.pipeline._engine.codec import PLAIN_TYPES, throughout
from decikit.types.decimal import Decimal

# Narrowest first; numpy's own scalars count as the Python type beside them.
_NUMBERS = ((bool, np.bool_), (int, np.integer), (float, np.floating))


def amounts(x: Any) -> Any:
    """`x` with every `Decimal` of ours in it as Python's own, which polars reads exactly and not through a float."""
    return throughout(_amount, x)


def _amount(x: Any) -> Any:
    return decimal.Decimal(x.raw).scaleb(-x.scale) if isinstance(x, Decimal) else x


def rows_frame(rows: list, schema_overrides: Mapping[str, Any] | None = None) -> pl.DataFrame:
    """Records as a frame; where a list or a nested field holds both ints and floats, its ints become floats.

    Examples
    --------
    ```python
    rows_frame([{"xs": [1, 2.5]}])["xs"].to_list()   # [[1.0, 2.5]]
    ```
    """
    try:
        return pl.from_dicts(rows, schema_overrides=schema_overrides, infer_schema_length=None)
    except TypeError:
        # Polars widens numbers between rows, but refuses two kinds of them inside one row.
        rows = _widened(rows)
    return pl.from_dicts(rows, schema_overrides=schema_overrides, infer_schema_length=None)


def _widened(rows: list) -> list:
    # Per field, so an int id beside a mixed amount stays an int. One that also holds text is left for polars to refuse.
    kinds: dict[tuple, set[int]] = {}

    def note(x: Any, path: tuple) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                note(v, (*path, k))
        elif isinstance(x, (list, tuple)):
            for v in x:
                note(v, (*path, None))
        elif x is not None:
            kinds.setdefault(path, set()).add(next((i for i, t in enumerate(_NUMBERS) if isinstance(x, t)), -1))

    def widen(x: Any, path: tuple) -> Any:
        if isinstance(x, dict):
            return {k: widen(v, (*path, k)) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [widen(v, (*path, None)) for v in x]
        # An int no float holds exactly is left too: refused, not rounded.
        return wide if x is not None and path in to and (wide := to[path](x)) == x else x

    note(rows, ())
    to = {path: _NUMBERS[max(found)][0] for path, found in kinds.items() if len(found) > 1 and -1 not in found}
    return widen(rows, ())


def loosen(name: str, values: Sequence) -> list:
    """`values` with every dict key turned into text and every amount exact, so JSON, CSV and Arrow can carry them.

    Raises `ValueError` if one field holds different kinds of value (a number
    beside text): polars would turn the numbers into text. An int beside a
    float is fine, it widens. Declare a TypedDict to get the field checked
    where the step returns it.
    """
    kinds: dict[tuple, set[str]] = {}

    def walk(x: Any, path: tuple) -> Any:
        if x is None:
            return x
        if isinstance(x, dict):
            kinds.setdefault(path, set()).add("dict")
            return {str(k): walk(v, (*path, str(k))) for k, v in x.items()}
        if isinstance(x, list):
            kinds.setdefault(path, set()).add("list")
            return [walk(v, (*path, "[]")) for v in x]
        if type(x) not in PLAIN_TYPES:   # a tuple is one value here, with whatever amounts it holds
            x = amounts(x)
        kinds.setdefault(path, set()).add("number" if isinstance(x, (int, float, np.integer, np.floating))
                                          and not isinstance(x, bool) else type(x).__name__)
        return x

    out = [walk(x, ()) for x in values]
    for path, found in kinds.items():
        if len(found) > 1:
            field = ".".join(path) or "(the value)"
            raise ValueError(f"output '{name}', field {field}: holds {' and '.join(sorted(found))} in different rows; "
                             "return one type per field, or declare a TypedDict")
    return out
