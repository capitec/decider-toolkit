import math
from typing import Any, Literal

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.pipeline.steps.scorecard import BinsStep
from decikit.types.bins import Bin, Bins, NanHandling, _missing_index, _values
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

To = Literal["woe", "bin", "index"]


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function(bind=BinsStep.bind)
def apply_bins(
    feature: float | int | str | None,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> float | int | str | None:
    """
    Map a feature to the WOE, label or index of its bin, using fitted bins.

    Each value is matched to its bin in ``bins``: a special value first (an exact
    match on its code), then a group of categories, then the interval it falls in,
    with the edge convention of ``bins.closed``. A number matches only numeric codes
    and categories, and text only text ones; a bool is the text ``"true"`` or
    ``"false"``, as ``fit_bins`` levels a Boolean feature, and the number 1 or 0 in an
    interval or where ``bins`` holds no text. A missing value (null or NaN), and
    a value in no bin such as a category not seen when fitting, go to the missing
    bin. No target is needed, so any sample (train, test, out-of-time, production)
    can be transformed with the bins fitted on development data.

    Parameters
    ----------
    feature : float | int | str | None | PandasSeries | PolarsExpr | PolarsSeries
        Feature to transform.
    bins : Bins
        Fitted bins for the feature, as ``fit_bins`` returns them. ``to="woe"``
        needs every bin's WOE set.
    to : {"woe", "bin", "index"}, default="woe"
        What each value is mapped to: the WOE of its bin (float), the bin's label
        (an Enum of the labels in bin order), or the bin's position in ``bins``
        (int, from 0).
    nan_handling : {"missing", "error"}, default="missing"
        What a NaN does: go to the missing bin like a null, or raise a ``ValueError`` naming the
        feature. A pandas NaN is a null, so it never raises.

    Returns
    -------
    float | int | str | None | PandasSeries | PolarsExpr | PolarsSeries
        The return type matches the input type. The output keeps the feature's
        name, so ``with_columns`` replaces the feature with its encoding. A value
        that matches no bin when ``bins`` has no missing bin is null.

    Notes
    -----
    As a pipeline step, ``apply_bins.bind(bins=..., to="woe")`` reads the column
    ``bins.feature`` and writes ``{feature}_woe`` (or ``{feature}_index``); a label
    output is not a step.

    Changed from Credit Crate: was ``woe_transform``, which recomputed the WOE from
    the target and a bare cut list on every call. Special values are now matched
    exactly instead of by inserting the edges ``v`` and ``v + 1``, which put ``v``
    in a bin with real values.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "credit_score": [580, 620, 680, 720, 750, 800],
    ...     "default_rate": [1, 1, 0, 0, 0, 0],
    ... })
    >>> bins = fit_bins(df["credit_score"], df["default_rate"], method=ManualBinning([600, 650, 700, 750]))
    >>> df.with_columns(apply_bins(pl.col("credit_score"), bins))
    shape: (6, 2)
    ┌──────────────┬──────────────┐
    │ credit_score ┆ default_rate │
    │ ---          ┆ ---          │
    │ f64          ┆ i64          │
    ╞══════════════╪══════════════╡
    │ -1.686399    ┆ 1            │
    │ -1.686399    ┆ 1            │
    │ 0.510826     ┆ 0            │
    │ 1.021651     ┆ 0            │
    │ 1.021651     ┆ 0            │
    │ 0.510826     ┆ 0            │
    └──────────────┴──────────────┘

    >>> apply_bins(640, bins, to="bin")
    '(600, 650]'
    >>> apply_bins(None, bins, to="index")
    5
    """
    index = _match(feature, bins, nan_handling)
    if index is None:
        return None
    return _values(bins, to)[index]


@apply_bins.register
def _apply_bins_expr(
    feature: Expr,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> Expr:
    index = _index_expr(feature, bins, nan_handling, _missing_index(bins))
    if to == "index":
        return index.name.keep()
    dtype = pl.Enum(bins.labels) if to == "bin" else pl.Float64
    return index.replace_strict(list(range(len(bins.bins))), _values(bins, to), return_dtype=dtype).name.keep()


@apply_bins.register
def _apply_bins_polars(
    feature: PolarsSeries,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> PolarsSeries:
    return feature.to_frame().select(_apply_bins_expr(pl.col(feature.name), bins, to, nan_handling)).to_series()


@apply_bins.register
def _apply_bins_pandas(
    feature: PandasSeries,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> PandasSeries:
    result = _apply_bins_polars(series_from_pandas(feature, "__series__"), bins, to, nan_handling).to_pandas()
    result.name = feature.name
    result.index = feature.index
    return result


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _in_interval(x: float, b: Bin, closed: str) -> bool:
    lo, hi = b.lower_bound, b.upper_bound
    if closed == "right":
        return (lo is None or x > lo) and (hi is None or x <= hi)
    return (lo is None or x >= lo) and (hi is None or x < hi)


def _holds_text(bins: Bins) -> bool:
    """Whether any code or category is text, which is when a bool matches them as `"true"` or `"false"`, not 1 or 0."""
    return any(isinstance(x, str) for b in bins.bins for x in (b.special.code if b.special else None, *(b.categories or ())))


def _match(value: Any, bins: Bins, nan_handling: NanHandling = "missing") -> int | None:
    """The position of the bin `value` falls in: special codes first, then categories, then intervals."""
    missing = _missing_index(bins)
    if value is None:
        return missing
    if isinstance(value, float) and math.isnan(value):
        if nan_handling == "error":
            raise ValueError("the feature is NaN and nan_handling is 'error'")
        return missing
    level = str(value).lower() if isinstance(value, bool) and _holds_text(bins) else value
    for i, b in enumerate(bins.bins):
        code = None if b.special is None else b.special.code
        if code is not None and code == level and isinstance(level, str) == isinstance(code, str):
            return i
    for i, b in enumerate(bins.bins):
        if b.categories and level in b.categories:
            return i
    if isinstance(value, (int, float)):
        for i, b in enumerate(bins.bins):
            if b.kind == "interval" and _in_interval(value, b, bins.closed):
                return i
    return missing


def _reject_nan(s: pl.Series) -> pl.Series:
    if s.is_nan().any():
        raise ValueError(f"'{s.name}' holds a NaN and nan_handling is 'error'")
    return s


def _index_expr(feature: pl.Expr, bins: Bins, nan_handling: NanHandling, unmatched: int | None,
                dtype: pl.DataType | None = None) -> pl.Expr:
    """The bin position of every value, in the order `_match` checks, and `unmatched` for a value in no bin.

    The column's dtype decides how a value matches; without `dtype` it is read when the expression runs.
    """
    if dtype is None:
        return feature.map_batches(lambda s: s.to_frame().select(
            _index_expr(pl.col(s.name), bins, nan_handling, unmatched, s.dtype)).to_series(), pl.UInt32)
    missing = feature.is_null()
    if dtype.is_float():
        missing = missing | (feature.map_batches(_reject_nan, dtype) if nan_handling == "error" else feature).is_nan()
    # A number matches the numeric codes and levels; any other column (String, Categorical, Enum) matches as text.
    numeric = dtype.is_numeric() or (dtype == pl.Boolean and not _holds_text(bins))
    kind = pl.Float64 if numeric else pl.String
    value = feature.cast(kind)
    branches: list[tuple[pl.Expr, int | None]] = [(missing, _missing_index(bins))]
    for i, b in enumerate(bins.bins):
        code = None if b.special is None else b.special.code
        if code is not None and isinstance(code, str) != numeric:
            branches.append((value == pl.lit(code, kind), i))
    for i, b in enumerate(bins.bins):
        levels = [c for c in b.categories or () if isinstance(c, str) != numeric]
        if levels:
            branches.append((value.is_in(pl.Series(levels, dtype=kind).implode()), i))
    for i, b in enumerate(bins.bins):
        if b.kind == "interval":
            lo, hi = b.lower_bound, b.upper_bound
            conditions = []
            if lo is not None:
                conditions.append(feature > lo if bins.closed == "right" else feature >= lo)
            if hi is not None:
                conditions.append(feature <= hi if bins.closed == "right" else feature < hi)
            branches.append((pl.all_horizontal(conditions) if conditions else pl.lit(True), i))
    chain: Any = pl
    for condition, i in branches:
        chain = chain.when(condition).then(pl.lit(i, dtype=pl.UInt32))
    return chain.otherwise(pl.lit(unmatched, dtype=pl.UInt32))
