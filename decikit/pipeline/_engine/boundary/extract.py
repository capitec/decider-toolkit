from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Sequence

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary._arrow.plan import BOOL, F64, I64, STR, FramePlan
from decikit.pipeline._engine.boundary._arrow.view import FrameView
from decikit.pipeline._engine.boundary.convert import Rule, in_rows, rule_for, series_of
from decikit.pipeline._engine.ir.decls import Input

# By the kind of the array a rule stores in: what the import reads a column as, and the dtypes it reads without a
# conversion. UInt64 is not one: its values above 2**63 - 1 would wrap negative.
_NATIVE = {"f": (F64, (pl.Float64, pl.Float32)), "b": (BOOL, (pl.Boolean,)), "O": (STR, (pl.String,)),
           "i": (I64, (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32))}


# A NamedTuple: a frozen dataclass costs a microsecond more a column on a one-row call.
class ExtractedColumn(NamedTuple):
    """One input column, read-only and C-contiguous, in the dtype the kernel is typed against.

    Parameters
    ----------
    values : np.ndarray
        float64 / int64 / bool, or an `(n, 2)` int64 table of
        `(address, byte length)` spans for a `bytes` input (length -1 for a null).
    validity : np.ndarray | None
        the per-row mask, `None` when the column has no nulls.
    """

    values: np.ndarray
    validity: np.ndarray | None


@dataclass(frozen=True)
class ExtractedFrame:
    """Every declared input of `extract_frame`, plus the frame the kernel reads.

    `kernel_frame` is the frame after casts; it keeps the memory a `bytes`
    input's spans point into alive.
    """

    columns: dict[str, ExtractedColumn]
    kernel_frame: pl.DataFrame


# Keyed by the whole schema: a pipeline sees a handful of schemas in its life.
# ponytail: unbounded, bound it if schemas ever vary per request.
@lru_cache(maxsize=None)
def _schema_plan(inputs: tuple[Input, ...], columns: tuple[str, ...], dtypes: tuple[pl.DataType, ...]
                 ) -> tuple[list[str] | None, tuple[tuple[int, str, Rule], ...], FramePlan]:
    # The columns to export (`None` for the frame as it is), the conversions as (position, name, rule), and the frame plan of
    # the declared columns.
    kept = None
    if any("Null" in str(t) for t in dtypes):
        # The Arrow import refuses polars' `Null`, even inside a struct, which a column nobody reads may hold.
        kept = [i.name for i in inputs]
        dtypes, columns = tuple(dtypes[columns.index(name)] for name in kept), tuple(kept)
    position = {name: k for k, name in enumerate(columns)}
    casts, specs = [], []
    for decl in inputs:
        rule, at = rule_for(decl.annotation), position[decl.name]
        kind, native = _NATIVE[rule.dtype.kind]
        # An integer column holds whole units of money, not the int64s a Decimal is stored as.
        if rule.scale is not None or dtypes[at] not in native:
            casts.append((at, decl.name, rule))
        specs.append((decl.name, kind))
    return kept, tuple(casts), FramePlan(specs, columns)


def cast_frame(frame: pl.DataFrame, casts: Sequence[tuple[int, str, Rule]]) -> pl.DataFrame:
    """A new frame with each `(position, name, rule)` column converted; the caller's frame is never re-typed."""
    # clone + replace_column is ~10 us a column against ~40 us for with_columns' lazy planner.
    out = frame.clone()
    for at, name, rule in casts:
        s = series_of(frame.get_column(name), rule, in_rows(f"input '{name}'", frame.height))
        out.replace_column(at, s.cast(pl.String) if rule.takes else s)
    return out


# FrameViews hold row buffers, so they're pooled per thread: serving runs concurrent calls on one pipeline.
_local = threading.local()


def extract_frame(frame: pl.DataFrame, inputs: Sequence[Input]) -> ExtractedFrame:
    """Read every declared input out of a polars frame in one Arrow export.

    Every input must be a column of `frame`, and reads as OPTIONAL whatever
    its null policy: a null keeps its kind's default value and clears its bit
    in the column's validity mask, which is `None` when the column has no
    nulls. The caller applies the policy. A column of another dtype is converted
    first, by the rules of `boundary/convert.py`, and a value its type does not
    take is refused by column and row. Exporting rechunks `frame` in place when
    no cast was needed.

    Examples
    --------
    ```python
    ex = extract_frame(df, [Input("income", float), Input("bonus", float | None, NullPolicy.OPTIONAL)])
    ex.columns["income"].values   # float64, read-only
    ex.columns["bonus"].validity  # bool mask, or None without nulls
    ```
    """
    kept, casts, fp = _schema_plan(tuple(inputs), tuple(frame.columns), tuple(frame.dtypes))
    if kept is not None:
        frame = frame.select(kept)
    kernel_frame = cast_frame(frame, casts) if casts else frame
    columns: dict[str, ExtractedColumn] = {}
    views = _local.__dict__.setdefault("views", {})
    # Popped while in use, so a re-entrant call on the same thread gets its own.
    view = views.pop(fp, None) or FrameView(fp)
    try:
        view.bind(kernel_frame)
        values, masks = view.columns()
        for decl, x, mask in zip(inputs, values, masks):
            columns[decl.name] = ExtractedColumn(x, mask)
    finally:
        view.release()
        views[fp] = view
    return ExtractedFrame(columns, kernel_frame)
