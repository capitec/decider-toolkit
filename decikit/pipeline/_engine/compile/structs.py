"""`Struct[Item]`: a struct column as one record per row, for a compiled step.

Physical shape: a numpy record array with one field per `Item` field, so row
`i` is `records[i]` and a step reads `applicant["income"]` the same way in
Python and in a kernel. Fields are read out of Arrow's flat child arrays
through the boundary an ordinary column uses.
"""
from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary.whole import int64_array, refuse_text
from decikit.pipeline._engine.ir.decls import KIND_DTYPES, TYPED, Input, NullPolicy, feature_kind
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
        raise TypeError(f"Struct[...] field {bad[0]!r} is {bad[1]}; a record field must be float, int or "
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
    elif (names := values.dtype.names) is not None:
        # Records a compiled step wrote as another Item: read by name, as a dict is.
        _from_dicts(schema, [dict(zip(names, row)) for row in values.tolist()], out, name, path)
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


def check_fields(schema: Schema, values: np.ndarray, name: str) -> None:
    """Refuse text in a float, int or bool field of `values`' dicts, and a float that is not whole in an `int` field.

    `values` may also be the records a compiled step wrote, whose fields are all numbers.
    """
    if values.dtype.names is not None:
        for f, t in schema:
            if t is int and f in values.dtype.names and values.dtype[f].kind == "f":
                int64_array(values[f].tolist(), lambda i: _subject(name, f, i, len(values)))
        return
    numbers = [(f, t) for f, t in schema if t in TYPED]
    for i, row in enumerate(values.tolist() if numbers else ()):
        if isinstance(row, Mapping):
            for f, t in numbers:
                if type(x := row.get(f)) is not t and x is not None:
                    _number(x, t, name, f, i, len(values))


def _number(value: Any, t: type, name: str, field: str, row: int, n: int) -> None:
    subject = lambda _: _subject(name, field, row, n)
    refuse_text((value,), KIND_DTYPES[feature_kind(t)], subject)
    if t is int:
        int64_array([value], subject)


def _subject(name: str, field: str, row: int, n: int) -> str:
    return f"input '{name}.{field}'" + (f" (row {row})" if n > 1 else "")


def _from_dicts(schema: Schema, values: Sequence, out: np.ndarray, name: str, path: str) -> None:
    views = [out[f] for f, _ in schema]
    for i, row in enumerate(values):
        if row is None:
            continue
        if not isinstance(row, Mapping):
            raise TypeError(f"input {name!r} of step {path!r} is declared Struct[...], but row {i} holds "
                            f"{type(row).__name__}, not a struct; declare the type the data has")
        for (f, t), view in zip(schema, views):
            value = row.get(f, _MISSING)
            if value is _MISSING:
                raise ValueError(f"input {name!r} of step {path!r} has no field {f!r} on row {i}; "
                                 f"the value has {sorted(row)}")
            if value is None:
                raise MissingInputError(f"{name}.{f}", path, 1, len(values),
                                        fix=f"Fill the field, or declare '{name}' as a plain `dict`.")
            if type(value) is not t:
                _number(value, t, name, f, i, len(values))
            view[i] = value
