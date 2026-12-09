from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Sequence

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary._arrow.plan import FramePlan
from decikit.pipeline._engine.boundary._arrow.view import FrameView
from decikit.pipeline._engine.boundary.dtypes import ColumnPlan, cast_frame, plan_column
from decikit.pipeline._engine.concurrency import checkin, checkout
from decikit.pipeline._engine.ir.decls import FeatureKind, Input, feature_kind
from decikit.pipeline._engine.types import decimal_scale


# A NamedTuple: a frozen dataclass costs a microsecond more a column on a one-row call.
class ExtractedColumn(NamedTuple):
    """One input column, read-only and C-contiguous, in the dtype the kernel is typed against.

    Parameters
    ----------
    values : np.ndarray
        float64 / int64 / bool / int32 codes, or an `(n, 2)` int64 table
        of `(address, byte length)` spans for a `bytes` input (length -1 for a null).
    validity : np.ndarray | None
        the per-row mask, `None` when the column has no nulls.
    categories : tuple[str | None, ...] | None
        the exported dictionary a `str` input's codes index, when it has one.
    """

    name: str
    values: np.ndarray
    validity: np.ndarray | None
    plan: ColumnPlan
    categories: tuple[str | None, ...] | None = None


@dataclass(frozen=True)
class ExtractedFrame:
    """Every declared input of `extract_frame`, plus the frame the kernel reads.

    `kernel_frame` is the frame after casts; it keeps the memory a `bytes`
    input's spans point into alive.
    """

    columns: dict[str, ExtractedColumn]
    kernel_frame: pl.DataFrame


class _SchemaPlan:
    __slots__ = ("plans", "casts", "frame_plan")

    def __init__(self, inputs: Sequence[Input], columns: Sequence[str], dtypes: Sequence[pl.DataType]):
        position = {name: k for k, name in enumerate(columns)}
        self.plans: dict[str, ColumnPlan] = {}
        casts, specs = [], []
        for decl in inputs:
            kind = feature_kind(decl.annotation)
            scale = decimal_scale(decl.annotation)
            plan = plan_column(decl.name, dtypes[position[decl.name]], kind, scale)
            self.plans[decl.name] = plan
            if plan.cast is not None:
                casts.append((position[decl.name], plan))
            specs.append((decl.name, kind))
        self.casts = tuple(casts)
        self.frame_plan = FramePlan(specs, columns) if specs else None


# Keyed by the whole schema: a pipeline sees a handful of schemas in its life.
# ponytail: unbounded, bound it if schemas ever vary per request.
_schema_plan = lru_cache(maxsize=None)(_SchemaPlan)


def _checkout(plan: FramePlan) -> FrameView:
    # FrameViews hold row buffers, so they're pooled per thread: serving runs concurrent calls on one pipeline.
    return checkout("views", plan, FrameView)


def _checkin(plan: FramePlan, view: FrameView) -> None:
    view.release()
    checkin("views", plan, view)


def extract_frame(frame: pl.DataFrame, inputs: Sequence[Input], *, path: str = "") -> ExtractedFrame:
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
    sp = _schema_plan(tuple(inputs), tuple(frame.columns), tuple(frame.dtypes))
    kernel_frame = cast_frame(frame, sp.casts) if sp.casts else frame
    columns: dict[str, ExtractedColumn] = {}
    fp = sp.frame_plan
    if fp is None:
        return ExtractedFrame(columns, kernel_frame)
    view = _checkout(fp)
    try:
        view.bind(kernel_frame)
        values, masks = view.columns()
        for decl, x, mask, (kind, _) in zip(inputs, values, masks, fp.places):
            cats = view.dictionary(decl.name) if kind == FeatureKind.CODE else None
            columns[decl.name] = ExtractedColumn(decl.name, x, mask, sp.plans[decl.name], cats)
    finally:
        _checkin(fp, view)
    return ExtractedFrame(columns, kernel_frame)
