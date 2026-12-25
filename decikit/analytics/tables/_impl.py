"""Internals the decision-table step shares: encoder, matcher, reference and output helpers."""
from __future__ import annotations

import typing as t

import polars as pl

from decikit.analytics.tables._encode import Shape, check_columns, check_int_rows, dtypes, kind, pack, program, typed, variables
from decikit.analytics.tables._matcher import match
from decikit.analytics.tables._reference import reference
from decikit.analytics.tables.schema import check_rows, leaves
from decikit.analytics.trees._encode import exact, input_decl, kind_of


def output_choices(column: str, dtype: t.Any, data: t.Optional[list[dict]], default: t.Any, name: str) -> tuple[str, ...]:
    extra = () if default is None else (str(default),)
    if data is not None:
        return tuple(dict.fromkeys([str(r[column]) for r in data if r[column] is not None] + list(extra)))
    if dtype.base_type() is not pl.Enum:
        raise ValueError(f"{name}: output column {column!r} is a String and its rows come from params, so its "
                         "values aren't known up front; declare it {\"type\": \"Enum\", \"categories\": [...]}")
    return tuple(dict.fromkeys([*dtype.categories, *extra]))


def dtype_name(dtype: pl.DataType) -> t.Any:
    if isinstance(dtype, pl.List):
        return {"type": "List", "inner": dtype_name(dtype.inner)}
    return type(dtype).__name__
