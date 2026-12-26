"""`Struct[Item]`: a struct column as one record per row, for a compiled step.

Physical shape: a numpy record array with one field per `Item` field, so row
`i` is `records[i]` and a step reads `applicant["income"]` the same way in
Python and in a kernel. Fields are read out of Arrow's flat child arrays
through the boundary an ordinary column uses.
"""
from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary.convert import PLAIN, Rule, Subject, array_of, in_rows, one, rule_for
from decikit.pipeline._engine.ir.decls import KIND_DTYPES, TYPED, Input, NullPolicy, feature_kind
from decikit.pipeline._engine.types import plain_annotation
from decikit.exceptions import MissingInputError

Schema = tuple[tuple[str, Any], ...]

_MISSING = object()


def bad_field(schema: Schema) -> tuple[str, Any] | None:
    """The first field of `schema` a record can't hold, as `(name, type)`; `None` when all can."""
    return next(((name, t) for name, t in schema if t not in TYPED), None)


@functools.cache
def struct_dtype(schema: Schema) -> np.dtype:
    """The record dtype of `schema`, one per distinct field name/type sequence.

    Examples
    --------
    ```python
    struct_dtype((("income", float), ("age", int)))
    ```
    """
    bad = bad_field(schema)
    if bad is not None:
        raise TypeError(f"Struct[...] field {bad[0]!r} is {plain_annotation(bad[1])}; a record field must be float, int or "
                        "bool. A field that is itself a list or struct is nested data, which Struct[...] "
                        "cannot hold: annotate the input as dict instead.")
    return np.dtype([(name, KIND_DTYPES[feature_kind(t)]) for name, t in schema], align=True)


def build_struct(schema: Schema, values: np.ndarray, source: pl.Series | None,
                 name: str, path: str) -> np.ndarray:
    """One record per row of a struct column, read from its Arrow child arrays.

    `values` holds one `dict` (or `None`) per row, and is read only when
    `source` is not the frame's own struct column. A null struct is left to
    the reader's null policy; a null field, a missing field or a column that
    is not a struct raises, naming the field.

    Examples
    --------
    ```python
    build_struct((("income", float),), values, df["applicant"], "applicant", "p/afford")
    ```
    """
    out = np.empty(len(values), struct_dtype(schema))
    if source is not None and isinstance(source.dtype, pl.Struct):
        _from_arrow(schema, source, out, name, path)
    elif values.dtype == object:
        _from_dicts(schema, values, out, name, path)
    elif values.dtype == struct_dtype(schema):
        # Already the record array a compiled step produced.
        return values
    else:
        raise TypeError(f"input {name!r} of step {path!r} is declared Struct[...], but column {name!r} "
                        f"holds {values.dtype} values, not structs; declare the type the data has")
    return out


def _from_arrow(schema: Schema, source: pl.Series, out: np.ndarray, name: str, path: str) -> None:
    have = source.struct.fields
    absent = [f for f, _ in schema if f not in have]
    if absent:
        raise ValueError(f"input {name!r} of step {path!r} declares field(s) {absent} that column "
                         f"{name!r} does not have; it has {have}")
    # Zero-copy: polars hands back the child Series the struct already holds.
    fields = source.struct.unnest().select(f for f, _ in schema)
    fields.columns = [f"{name}.{f}" for f, _ in schema]
    from decikit.pipeline._engine.boundary.extract import extract_frame

    declared = [Input(f"{name}.{f}", t, NullPolicy.OPTIONAL) for f, t in schema]
    extracted = extract_frame(fields, declared)
    # A null struct is a null column value, which each reader's null policy owns; polars pushes it
    # down into every child, so only the fields null on a row the struct itself has are the field's own.
    whole = source.is_not_null().to_numpy() if source.null_count() else None
    for (f, _), decl in zip(schema, declared):
        col = extracted.columns[decl.name]
        if col.validity is not None:
            missing = ~col.validity if whole is None else ~col.validity & whole
            if missing.any():
                raise MissingInputError(decl.name, path, int(missing.sum()), len(out),
                                        fix=f"Fill the field in the frame, or declare '{name}' as a plain `dict`.")
        # A null row carries the kind's fill (NaN or 0); the null policy stops it being read.
        out[f] = col.values


@functools.cache
def _numbers(schema: Schema) -> tuple[tuple[str, type, Rule, frozenset], ...]:
    # Each number field with its rule and the types stored without a look at the value, once per schema: a record's
    # run has no time to look them up.
    return tuple((f, t, rule := rule_for(t), PLAIN[rule.dtype.kind]) for f, t in schema if t in TYPED)


def _field(name: str, field: str, n: int) -> Subject:
    return in_rows(f"input '{name}.{field}'", n)


def struct_rows(schema: Schema, values: np.ndarray, name: str) -> np.ndarray:
    """The dicts of a struct column for a step that runs in Python, each float, int or bool field as a kernel reads it.

    A null field stays `None`, and a field of another type is left as it is.
    """
    rows, numbers = values.tolist(), _numbers(schema)
    odd = {f for row in rows if type(row) is dict or isinstance(row, Mapping) for f, t, _, _ in numbers
           if (x := row.get(f)) is not None and (type(x) is not t or t is int and not -2**63 <= x < 2**63)}
    if not odd:
        return values
    rows = [dict(row) if isinstance(row, Mapping) else row for row in rows]
    for f, _, rule, _ in numbers:
        if f in odd:
            sent = [row.get(f) if isinstance(row, dict) else None for row in rows]
            stored, _ = array_of(sent, rule.dtype, _field(name, f, len(rows)))
            for row, was, x in zip(rows, sent, stored.tolist()):
                if was is not None:
                    row[f] = x
    return np.fromiter(rows, object, len(rows))


def _from_dicts(schema: Schema, values: np.ndarray, out: np.ndarray, name: str, path: str) -> None:
    rows, numbers = values.tolist(), _numbers(schema)

    def other(x: Any, i: int, f: str, rule: Rule) -> Any:
        if x is _MISSING:
            raise ValueError(f"input {name!r} of step {path!r} has no field {f!r} on row {i}; the value has {sorted(rows[i])}")
        if x is None:
            raise MissingInputError(f"{name}.{f}", path, 1, len(rows),
                                    fix=f"Fill the field, or declare '{name}' as a plain `dict`.")
        return one(x, rule, lambda _: _field(name, f, len(rows))(i))

    for i, row in enumerate(rows):
        if row is None:
            rows[i] = dict.fromkeys(out.dtype.names, 0)
        elif type(row) is not dict and not isinstance(row, Mapping):
            raise TypeError(f"input {name!r} of step {path!r} is declared Struct[...], but row {i} holds "
                            f"{type(row).__name__}, not a struct; declare the type the data has")
    try:
        out[:] = [tuple([x if type(x := row.get(f, _MISSING)) in plain else other(x, i, f, rule)
                         for f, _, rule, plain in numbers]) for i, row in enumerate(rows)]
    except OverflowError:
        for f, _, rule, _ in numbers:   # a plain number too large for its field: said by the rule
            array_of([row[f] for row in rows], rule.dtype, _field(name, f, len(rows)))
        raise
