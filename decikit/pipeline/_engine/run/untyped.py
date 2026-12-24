"""Columns of only nulls or empty lists, which polars types `Null`: the type a step declares, or a hint to declare one."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import polars as pl

from decikit.pipeline._engine.ir.decls import Input
from decikit.pipeline._engine.run.gathered import fitted
from decikit.pipeline._engine.run.state import annotated_dtype, declared_dtype
from decikit.pipeline._engine.types import decimal_info
from decikit.pipeline._engine.wiring.plan import Call


def _declared(annotation: Any) -> pl.DataType | None:
    if (info := decimal_info(annotation)) is not None:
        return pl.Decimal(38, info.scale)
    dtype = declared_dtype(annotation)
    # A record field polars has no type for (a date, a list) is an `Object`, which polars panics on casting nulls to.
    return None if _holds_object(dtype) else dtype


def _holds_object(dtype: Any) -> bool:
    if isinstance(dtype, pl.Struct):
        return any(_holds_object(f.dtype) for f in dtype.fields)
    return _holds_object(dtype.inner) if isinstance(dtype, (pl.List, pl.Array)) else dtype == pl.Object


def is_untyped(dtype: pl.DataType) -> bool:
    # Whether `dtype` is `Null`, or lists of it. A `Struct` is left alone; a null field is still a field, not
    # an empty column, and a reader falls back to Python rather than silently re-type it.
    while isinstance(dtype, (pl.List, pl.Array)):
        dtype = dtype.inner
    return dtype == pl.Null


def read_dtype(annotation: Any) -> Any:
    # The type a frame step's `reads` gives an untyped column, if polars has one.
    return annotated_dtype(annotation, _declared)


def typed_reads(frame: pl.DataFrame, reads: Iterable[Input]) -> pl.DataFrame:
    """`frame` with each untyped column in `reads` cast to the type declared there, where there is one."""
    for d in reads:
        s = frame.get_column(d.name, default=None)
        if (s is not None and is_untyped(s.dtype) and (dtype := read_dtype(d.annotation)) is not None
                and (cast := fitted(s, dtype)) is not None):
            frame = frame.with_columns(cast)
    return frame


def note_untyped(e: Exception, call: Call, frame: pl.DataFrame) -> None:
    """Add to polars' error in a frame step which columns it was given have no type, and how to declare one."""
    if not isinstance(e, pl.exceptions.PolarsError):
        return
    reads = frame.columns if call.reads is None else {v.name for v in call.reads}
    found = {name: t for name, t in frame.schema.items() if name in reads and is_untyped(t)}
    if not found:
        return
    name, dtype = next(iter(found.items()))
    example = f"reads={{{name!r}: {'str' if dtype == pl.Null else 'list[str]'}}}"
    fix = (f"declare what the step reads, as in {example}, or cast the column in the step"
           if call.reads is None else f"declare one, as in {example}")
    e.add_note(f"No type is known for {', '.join(map(repr, found))}: only nulls or empty lists there, and "
               f"nothing declares a type polars can name; {fix}.")


def as_numbers(values: np.ndarray, valid: np.ndarray | None, dtype: np.dtype) -> np.ndarray:
    # numpy casts no `None` to an int, so a null row is 0 under its mask.
    return (values if valid is None else np.where(valid, values, 0)).astype(dtype)
