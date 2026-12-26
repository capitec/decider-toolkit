from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Sequence

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary._arrow.plan import FramePlan
from decikit.pipeline._engine.boundary._arrow.view import FrameView
from decikit.pipeline._engine.boundary.dtypes import ColumnPlan, cast_frame, plan_column
from decikit.pipeline._engine.ir.decls import Input, feature_kind
from decikit.pipeline._engine.types import decimal_scale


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
                 ) -> tuple[list[str] | None, tuple[tuple[int, ColumnPlan], ...], FramePlan]:
    # The columns to export (`None` for the frame as it is), the casts as (position, plan), and the frame plan of
    # the declared columns.
    kept = None
    if any("Null" in str(t) for t in dtypes):
        # The Arrow import refuses polars' `Null`, even inside a struct, which a column nobody reads may hold.
        kept = [i.name for i in inputs]
        dtypes, columns = tuple(dtypes[columns.index(name)] for name in kept), tuple(kept)
    position = {name: k for k, name in enumerate(columns)}
    casts, specs = [], []
    for decl in inputs:
        kind = feature_kind(decl.annotation)
        plan = plan_column(decl.name, dtypes[position[decl.name]], kind, decimal_scale(decl.annotation))
        if plan.cast is not None:
            casts.append((position[decl.name], plan))
        specs.append((decl.name, kind))
    return kept, tuple(casts), FramePlan(specs, columns)


# FrameViews hold row buffers, so they're pooled per thread: serving runs concurrent calls on one pipeline.
_local = threading.local()


def extract_frame(frame: pl.DataFrame, inputs: Sequence[Input]) -> ExtractedFrame:
    """Read every declared input out of a polars frame in one Arrow export.

    Every input must be a column of `frame`, and reads as OPTIONAL whatever
    its null policy: a null keeps its kind's default value and clears its bit
    in the column's validity mask, which is `None` when the column has no
    nulls. The caller applies the policy. A column its kind can't read raises
    `ArrowKindError` (`NeedsKernelSplit` for nested columns) by name.
    Exporting rechunks `frame` in place when no cast was needed.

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
