import math
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.binning._bins_step import BinsStep
from decikit.types.bins import Bin, Bins, FeatureBins, NanHandling, _missing_index, _values
from decikit.types.data_frame import (
    Expr,
    PandasDataFrame,
    PandasSeries,
    PolarsDataFrame,
    PolarsLazyFrame,
    PolarsSeries,
)

To = Literal["woe", "bin", "index"]
Value = float | int | str | None


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function(bind=BinsStep.bind)
def apply_bins(
    data: Mapping[str, Value],
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> dict[str, Value]:
    """
    Map every feature of a table to the WOE, label or index of its bin, using fitted bins.

    Each column (or record key) is looked up in ``bins`` by name, and each of its
    values is matched to a bin: a special value first (an exact match on its code),
    then a group of categories, then the interval it falls in, with the edge
    convention of that feature's ``closed``. A number matches only numeric codes
    and categories, and text only text ones; a bool is the text ``"true"`` or
    ``"false"``, as ``fit_bins`` levels a Boolean feature. A missing value (null or
    NaN), and a value in no bin such as a category not seen when fitting, go to the
    missing bin. No target is needed, so any sample (train, test, out-of-time,
    production) can be transformed with the bins fitted on development data.

    Parameters
    ----------
    data : Mapping[str, float | int | str | None] | PolarsLazyFrame | PolarsDataFrame | PandasDataFrame | PolarsSeries | PandasSeries
        The table to transform: a record (one value per feature), a frame, or one
        named series. Every column or key must have bins in ``bins``; a feature of
        ``bins`` the data doesn't hold is skipped.
    bins : Bins
        Fitted bins per feature, as ``fit_bins`` returns them. ``to="woe"`` needs
        every bin's WOE set.
    to : {"woe", "bin", "index"}, default="woe"
        What each value is mapped to: the WOE of its bin (float), the bin's label
        (an Enum of the labels in bin order; a str in a record), or the bin's
        position in its feature's bins (int, from 0).
    nan_handling : {"missing", "error"}, default="missing"
        What a NaN does: go to the missing bin like a null, or raise a ``ValueError`` naming the
        feature. A pandas NaN is a null, so it never raises.

    Returns
    -------
    dict[str, float | int | str | None] | PolarsLazyFrame | PolarsDataFrame | PandasDataFrame | PolarsSeries | PandasSeries
        The same kind of table as the input, with every column replaced by its
        encoding under the same name, in the same order. A value that matches no
        bin when its feature has no missing bin is null (``None`` in a record).

    Raises
    ------
    ValueError
        If a column or key has no bins in ``bins``, or a series has no name.

    Notes
    -----
    As a pipeline step, ``apply_bins.bind(bins=..., to="woe")`` reads the column of
    every feature in ``bins`` and writes ``{feature}_woe`` (or ``{feature}_index``)
    next to it; a label output is not a step. To bind fewer features, pass a
    ``Bins`` of just those.

    Changed from Credit Crate: was ``woe_transform``, which recomputed the WOE from
    the target and a bare cut list on every call, one feature at a time. Special
    values are now matched exactly instead of by inserting the edges ``v`` and
    ``v + 1``, which put ``v`` in a bin with real values.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "credit_score": [580, 620, 680, 720, 750, 800],
    ...     "default_rate": [1, 1, 0, 0, 0, 0],
    ... })
    >>> bins = fit_bins(df, target="default_rate", method=ManualBinning([600, 650, 700, 750]))
    >>> apply_bins(df.select(list(bins)), bins)
    shape: (6, 1)
    ┌──────────────┐
    │ credit_score │
    │ ---          │
    │ f64          │
    ╞══════════════╡
    │ -1.686399    │
    │ -1.686399    │
    │ 0.510826     │
    │ 1.021651     │
    │ 1.021651     │
    │ 0.510826     │
    └──────────────┘

    >>> apply_bins({"credit_score": 640}, bins, to="bin")
    {'credit_score': '(600, 650]'}
    >>> apply_bins({"credit_score": None}, bins, to="index")
    {'credit_score': 5}
    """
    _check_features(data, bins, "keys")
    out: dict[str, Value] = {}
    for name, value in data.items():
        index = _match(value, bins[name], nan_handling, name)
        out[name] = None if index is None else _values(bins[name], to)[index]
    return out


@apply_bins.register
def _apply_bins_lazy(
    data: PolarsLazyFrame,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> PolarsLazyFrame:
    schema = data.collect_schema()
    _check_features(schema.names(), bins, "columns")
    return data.with_columns(_feature_expr(pl.col(name), bins[name], to, nan_handling, dtype)
                             for name, dtype in schema.items())


@apply_bins.register
def _apply_bins_frame(
    data: PolarsDataFrame,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> PolarsDataFrame:
    return _apply_bins_lazy(data.lazy(), bins, to, nan_handling).collect()


@apply_bins.register
def _apply_bins_pandas_frame(
    data: PandasDataFrame,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> PandasDataFrame:
    converted = pl.from_pandas(data, nan_to_null=True)
    result = _apply_bins_frame(converted, bins, to, nan_handling).to_pandas()
    result.columns = data.columns
    result.index = data.index
    return result


@apply_bins.register
def _apply_bins_polars(
    data: PolarsSeries,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> PolarsSeries:
    if not data.name:
        raise ValueError(f"apply_bins finds a series' bins by its name, and this series has none; "
                         f"name it after its feature, e.g. series.alias({next(iter(bins))!r})")
    _check_features([data.name], bins, "series")
    return _feature_series(data, bins[data.name], to, nan_handling)


@apply_bins.register
def _apply_bins_pandas(
    data: PandasSeries,
    bins: Bins,
    to: To = "woe",
    nan_handling: NanHandling = "missing",
) -> PandasSeries:
    if data.name is None:
        raise ValueError(f"apply_bins finds a series' bins by its name, and this series has none; "
                         f"name it after its feature, e.g. series.rename({next(iter(bins))!r})")
    name = str(data.name)
    _check_features([name], bins, "series")
    result = _feature_series(series_from_pandas(data, name), bins[name], to, nan_handling).to_pandas()
    result.name = data.name
    result.index = data.index
    return result


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _in_interval(x: float, b: Bin, closed: str) -> bool:
    lo, hi = b.lower_bound, b.upper_bound
    if closed == "right":
        return (lo is None or x > lo) and (hi is None or x <= hi)
    return (lo is None or x >= lo) and (hi is None or x < hi)


def _check_features(names: Iterable[str], bins: Bins, what: str) -> None:
    """Raise, naming them, if any of `names` (the data's columns or keys) has no bins."""
    unknown = [n for n in names if n not in bins]
    if unknown:
        held = list(bins)
        hint = ("name the series after one of them" if what == "series"
                else f"pass only the binned {what}, e.g. df.select({held!r})" if what == "columns"
                else f"pass only the binned keys, e.g. {{k: record[k] for k in {held!r}}}")
        raise ValueError(f"apply_bins has no bins for {what} {unknown}; the Bins holds {held}. To fix it, {hint}, "
                         "or fit bins for them with fit_bins")


def _feature_expr(feature: pl.Expr, bins: FeatureBins, to: To = "woe", nan_handling: NanHandling = "missing",
                  dtype: pl.DataType | None = None) -> Expr:
    """One feature's encoding, keeping its name; without `dtype` it is read when the expression runs."""
    index = _index_expr(feature, bins, nan_handling, _missing_index(bins), dtype)
    if to == "index":
        return index.name.keep()
    kind = pl.Enum(bins.labels) if to == "bin" else pl.Float64
    return index.replace_strict(list(range(len(bins.bins))), _values(bins, to), return_dtype=kind).name.keep()


def _feature_series(feature: PolarsSeries, bins: FeatureBins, to: To = "woe",
                    nan_handling: NanHandling = "missing") -> PolarsSeries:
    """One feature's encoding as a Series, whatever its name: for callers holding one `FeatureBins`."""
    return feature.to_frame().select(_feature_expr(pl.col(feature.name), bins, to, nan_handling, feature.dtype)).to_series()


def _match(value: Any, bins: FeatureBins, nan_handling: NanHandling = "missing", name: str | None = None) -> int | None:
    """The position of the bin `value` falls in: special codes first, then categories, then intervals."""
    missing = _missing_index(bins)
    if value is None:
        return missing
    if isinstance(value, float) and math.isnan(value):
        if nan_handling == "error":
            raise ValueError(f"{name or bins.feature or 'the feature'!r} is NaN and nan_handling is 'error'")
        return missing
    if isinstance(value, bool):
        value = str(value).lower()
    for i, b in enumerate(bins.bins):
        code = None if b.special is None else b.special.code
        if code is not None and code == value and isinstance(value, str) == isinstance(code, str):
            return i
    for i, b in enumerate(bins.bins):
        if b.categories and value in b.categories:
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


def _index_expr(feature: pl.Expr, bins: FeatureBins, nan_handling: NanHandling, unmatched: int | None,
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
    # A number matches the numeric codes and levels; any other column (String, Categorical, Enum, Boolean) matches as text.
    numeric = dtype.is_numeric()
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
