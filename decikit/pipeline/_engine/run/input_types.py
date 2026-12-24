"""What an input declared as text, a date or a time may hold: that type, a midnight for its date, and nothing else."""
from __future__ import annotations

import datetime as dt
import typing
from functools import lru_cache
from typing import Any, Callable

import polars as pl

from decikit.pipeline._engine.boundary.errors import ArrowKindError
from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.wiring.plan import Plan

# The polars types each may arrive in, its own first; `bytes` is also what a `Text` input is.
_TEXT = (pl.String, pl.Categorical, pl.Enum)
_COLUMNS: dict[type, tuple] = {str: _TEXT, bytes: (*_TEXT, pl.Binary), dt.date: (pl.Date,), dt.datetime: (pl.Datetime,),
                               dt.time: (pl.Time,), dt.timedelta: (pl.Duration,)}
_VALUES = {kind: (str, bytes) if kind is bytes else (kind,) for kind in _COLUMNS}
_PLAIN = {kind: frozenset((*types, type(None))) for kind, types in _VALUES.items()}


def _kind(annotation: Any) -> type | None:
    t = base_annotation(annotation)
    if typing.get_origin(t) is typing.Literal:
        given = [a for a in typing.get_args(t) if a is not None]
        return str if given and all(isinstance(a, str) for a in given) else None
    if isinstance(t, type) and issubclass(t, str):   # also an enum of strings
        return str
    return next((kind for kind in _COLUMNS if kind is t), None)


def level_inputs(plan: Plan) -> set[int]:
    """The versions a scorecard's text levels read: those also match a bool (as "true"), a NaN and a numeric special code."""
    return {v.id for c in plan.calls if c.node.kind == "row"
            for i, v in zip(c.node.inputs or (), c.reads or ()) if _kind(i.annotation) is str}


# Keyed by the plan's identity.
@lru_cache(maxsize=64)
def input_types(plan: Plan) -> dict[int, type]:
    """The `str`, `bytes`, `date`, `datetime`, `time` or `timedelta` each version is read as, by `NodeVersion.id`."""
    levels = level_inputs(plan)
    types = {v.id: kind for v in plan.versions if v.id not in levels and (kind := _kind(v.annotation)) is not None}
    steps: dict[int, set[type]] = {}
    for c in plan.calls:
        for i, v in zip(c.node.inputs or (), c.reads or ()):
            kind = _kind(i.annotation)
            if c.node.kind == "scalar" and kind is not None:
                steps.setdefault(v.id, set()).add(kind)
    for vid, kinds in steps.items():
        if len(kinds) == 1 or kinds == {str, bytes}:
            types[vid] = str if str in kinds else kinds.pop()
        else:
            # Readers that disagree (after a frame step, or of an item's field) each get the value as it came.
            types.pop(vid, None)
    return types


def as_declared(values: list, kind: type, name: Callable[[int], str], source: str = "") -> list:
    """`values` as `kind`: a date is its midnight and back; any other type raises `ArrowKindError` naming `name(i)`.

    Examples
    --------
    ```python
    as_declared([datetime(2024, 1, 1)], date, lambda i: "'opened'")   # [date(2024, 1, 1)]
    as_declared([71], str, lambda i: "'postal'")                      # ArrowKindError
    ```
    """
    if _PLAIN[kind].issuperset(map(type, values)):
        return values
    out = list(values)
    for i, x in enumerate(values):
        if kind is dt.date and isinstance(x, dt.datetime):
            if x.time() == dt.time():
                out[i] = x.date()
                continue
        elif x is None or isinstance(x, _VALUES[kind]):
            continue
        elif kind is dt.datetime and isinstance(x, dt.date):
            out[i] = dt.datetime(x.year, x.month, x.day)
            continue
        label = "string" if kind in (str, bytes) else kind.__name__
        raise ArrowKindError(f"{name(i)} is a {label} input, but got {type(x).__name__} {x!r:.80}"
                             f"{source}; cast it to a {label}, or declare the type the data has")
    return out


def column_as_declared(s: pl.Series, kind: type | None, name: str | None = None) -> pl.Series:
    """`s` as a column of `kind` (`None` takes any column), by the rules of `as_declared`; `name` is what an error calls it."""
    if kind is None or s.dtype in _COLUMNS[kind]:
        return s
    values = as_declared(s.to_list(), kind, lambda i: name or f"'{s.name}'", f" (column type {s.dtype})")
    return pl.Series(s.name, values, dtype=pl.Object if s.dtype == pl.Object else _COLUMNS[kind][0])
