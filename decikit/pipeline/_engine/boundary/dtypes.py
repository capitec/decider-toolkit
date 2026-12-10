"""Which polars dtypes each declared kind reads natively, which need one cast first, and which can't cross."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import polars as pl

from decikit.pipeline._engine.boundary._arrow.plan import BOOL, CODE, F64, I64, STR
from decikit.pipeline._engine.ir.decls import FeatureKind
from decikit.pipeline._engine.boundary.errors import ArrowKindError, NeedsKernelSplit
from decikit.pipeline._engine.boundary.whole import check_series


@dataclass(frozen=True)
class ColumnPlan:
    """How one declared input crosses the boundary.

    Parameters
    ----------
    cast : pl.DataType | None
        the polars dtype exported instead, or `None` when the kind reads the frame's dtype as is.
    scale : int | None
        for a Decimal input, its scale: the column reads as the int64 mantissa at that scale.
    """

    name: str
    cast: pl.DataType | None
    scale: int | None = None


# Temporal types cross as their storage integer.
_INTEGERS = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
_TEMPORAL = (pl.Date, pl.Datetime, pl.Duration, pl.Time)
_NATIVE: dict[FeatureKind, tuple] = {
    F64: (pl.Float64, pl.Float32),
    # UInt64 is not native: its values above 2**63 - 1 would wrap negative, so it takes the strict Int64 cast.
    I64: tuple(t for t in _INTEGERS if t is not pl.UInt64) + _TEMPORAL,
    BOOL: (pl.Boolean,),
    STR: (pl.String,),
}
_CANONICAL: dict[FeatureKind, pl.DataType] = {F64: pl.Float64(), I64: pl.Int64(), BOOL: pl.Boolean(), STR: pl.String()}
_NO_FLAT_FORM = (pl.Object, pl.Binary, pl.Unknown)


def plan_column(name: str, dtype: pl.DataType, kind: FeatureKind, scale: int | None = None) -> ColumnPlan:
    """Decide from the dtype alone whether `kind` reads it natively, needs one cast, or can't read it.

    A pair with no cast (a String declared `float`) is left for the import to
    refuse by Arrow type. Nested and object dtypes raise `NeedsKernelSplit`.
    A Decimal input (`scale` set) reads a polars Decimal or integer column as
    its int64 mantissa at that scale. A `str` input is refused: its values
    stay Python strings.

    >>> plan_column("amount", pl.Float64(), FeatureKind.I64).cast
    Int64
    """
    if kind is CODE:
        raise ArrowKindError(f"column {name!r} is declared str; the boundary reads float, int, bool, Decimal "
                             "and bytes inputs")
    base = dtype.base_type()
    if dtype.is_nested() or base in _NO_FLAT_FORM:
        raise NeedsKernelSplit(name, dtype, reason="nested/object columns do not enter the kernel")
    if scale is not None and (base is pl.Decimal or dtype.is_integer()):
        return ColumnPlan(name, pl.Int64(), scale)
    if (scale is not None and base is not pl.Null) or base in _NATIVE[kind]:
        return ColumnPlan(name, None)
    castable = (base is pl.Null
                or kind in (F64, I64, BOOL) and (dtype.is_numeric() or base is pl.Boolean or base in _TEMPORAL)
                or kind is STR and base in (pl.Categorical, pl.Enum))
    return ColumnPlan(name, _CANONICAL[kind] if castable else None)


def decimal_mantissa(series: pl.Series, scale: int) -> pl.Series:
    """A polars Decimal or integer Series as the int64 mantissa at `scale`, rescaled half-even; overflow raises."""
    # Polars rescales a Decimal half-even and an integer to whole units; either overflow is an error.
    if not (isinstance(series.dtype, pl.Decimal) and series.dtype.scale == scale):
        series = series.cast(pl.Decimal(38, scale), strict=True)
    return series.to_physical().cast(pl.Int64, strict=True)


def cast_series(series: pl.Series, plan: ColumnPlan) -> pl.Series:
    """Apply `plan.cast` to one column; a failed cast raises `NeedsKernelSplit` naming it."""
    if plan.cast is None:
        return series
    if plan.cast == pl.Int64 and plan.scale is None and (series.dtype.is_float() or series.dtype == pl.Decimal):
        check_series(series)
    try:
        base = series.dtype.base_type()
        if plan.scale is not None:
            return decimal_mantissa(series, plan.scale)
        if base in _TEMPORAL:
            return series.to_physical().cast(plan.cast, strict=True)
        return series.cast(plan.cast, strict=True)
    # A Rust panic surfaces as pyo3's PanicException, which is not an Exception.
    except BaseException as exc:  # noqa: BLE001
        why = (f"a value does not fit a Decimal at scale {plan.scale} in int64 (at most "
               f"{(2 ** 63 - 1) / 10 ** plan.scale}): {exc!r}" if plan.scale is not None
               else f"frame-tier cast to {plan.cast} failed: {exc!r}")
        raise NeedsKernelSplit(plan.name, series.dtype, reason=why) from exc


def cast_frame(frame: pl.DataFrame, casts: Sequence[tuple[int, ColumnPlan]]) -> pl.DataFrame:
    """A new frame with each `(position, plan)` column cast; the caller's frame is never re-typed."""
    # clone + replace_column is ~10 us a column against ~40 us for with_columns' lazy planner.
    out = frame.clone()
    for pos, plan in casts:
        out.replace_column(pos, cast_series(frame.get_column(plan.name), plan))
    return out
