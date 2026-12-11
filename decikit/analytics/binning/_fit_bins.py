import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.binning._methods import BinningMethod, QuantileBinning
from decikit.types.bins import Bins, FeatureBins, SpecialCode
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries
from decikit.types.variables import SpecialValue


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def fit_bins(
    feature: PolarsSeries,
    target: PolarsSeries | None = None,
    method: BinningMethod = QuantileBinning(),
    special_values: Sequence[SpecialCode] | None = None,
    weight: PolarsSeries | None = None,
    *,
    parallel: bool = True,
) -> Bins:
    """
    Fit the bins of a feature, or of every feature of a frame, on development data,
    with a labelled missing bin, a bin per special value and the WOE of every bin.

    The method object decides the cuts (or, for a categorical feature, the groups of
    levels) from the feature's real values: nulls, NaN and the special values are
    taken out first, so they never distort the cuts, and each gets a bin of its own.
    Given a target, every bin's WOE is set from ``iv_table`` on the same data, so
    the result can be passed straight to ``apply_bins``.

    Parameters
    ----------
    feature : PolarsSeries | PandasSeries | PolarsDataFrame | PolarsLazyFrame | PandasDataFrame
        Feature to bin. A numeric feature gets interval bins; a String, Categorical,
        Enum or Boolean one gets groups of levels. With a frame, every column except
        ``target`` and ``weight`` is binned, with the same method and special values.
    target : PolarsSeries | PandasSeries | str | None, default=None
        Binary target (1 = bad, 0 = good) aligned to ``feature``. Required for
        ``OptimalBinning``; used for the WOE with every method. Without it the bins
        have no WOE. With a frame, the name of its target column.
    method : QuantileBinning | ManualBinning | OptimalBinning, default=QuantileBinning()
        Binning method object with its own settings.
    special_values : list[int | float | str | SpecialValue] | None, default=None
        Sentinel codes (e.g. ``-999`` for "no bureau hit") that are not real
        measurements. Each gets its own bin, matched exactly, whatever the method.
    weight : PolarsSeries | PandasSeries | str | None, default=None
        Row weight, used by the method and for the WOE. With a frame, the name of its
        weight column. A missing, NaN, negative or infinite weight raises a ``ValueError``.
    parallel : bool, default=True
        With a frame, fit the columns in parallel threads, one per CPU core. ``False``
        fits them one after another, for when the caller already runs in parallel or
        needs a single thread. A Series is always fitted in the calling thread.

    Returns
    -------
    Bins
        Fitted, serialisable bins by feature name, one ``FeatureBins`` per feature:
        for a Series just that one (``bins["age"]``; an unnamed Series is named
        ``feature``), for a frame every binned column, in column order. Each holds the
        interval bins (or groups) in order, one bin per special value, and the
        ``missing`` bin.

    Notes
    -----
    With a frame, the method runs for several columns at once, in a pool of one
    thread per CPU core: polars' quantiles and the ``OptimalBinning`` solver release
    the GIL, so a frame of many features fits in a fraction of the time. The rest
    (taking out nulls and special values, the WOE) runs one column at a time, and the
    result is the same with ``parallel=False``. An error names the column it came
    from.

    Changed from Credit Crate: was ``find_bin_buckets``. ``strategy``, ``bin_count``
    and ``config`` collapse into one ``method`` object, and it returns ``Bins``
    instead of a bare cut list, so the bins can be applied to any sample without
    the target.

    Examples
    --------
    >>> import polars as pl
    >>> feature = pl.Series("variable", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    >>> target = pl.Series("label", [0, 0, 1, 0, 1, 0, 1, 1, 1, 1])
    >>> bins = fit_bins(feature, target, method=QuantileBinning(5))
    >>> bins["variable"].labels
    ('(-inf, 3]', '(3, 5]', '(5, 6]', '(6, 8]', '(8, inf]', 'missing')
    >>> [round(b.woe, 3) for b in bins["variable"].bins]
    [0.879, 0.368, 1.466, -1.242, -1.242, 0.0]

    Every feature of a frame at once:

    >>> bins = fit_bins(train, target="bad", method=QuantileBinning(5), special_values=[-999])
    >>> bins["income"].labels
    """
    feature = feature if feature.name else feature.alias("feature")
    prepared = _prepare(feature, target, special_values, weight)
    return Bins(features={feature.name: _bins(prepared, _fit(method, prepared), method, special_values)})


@fit_bins.register
def _fit_bins_pandas(
    feature: PandasSeries,
    target: PandasSeries | None = None,
    method: BinningMethod = QuantileBinning(),
    special_values: Sequence[SpecialCode] | None = None,
    weight: PandasSeries | None = None,
    *,
    parallel: bool = True,
) -> Bins:
    return fit_bins(
        series_from_pandas(feature, "feature"),
        None if target is None else series_from_pandas(target, "target"),
        method,
        special_values,
        None if weight is None else series_from_pandas(weight, "weight"),
        parallel=parallel,
    )


@fit_bins.register
def _fit_bins_lazy(
    feature: PolarsLazyFrame,
    target: str | None = None,
    method: BinningMethod = QuantileBinning(),
    special_values: Sequence[SpecialCode] | None = None,
    weight: str | None = None,
    *,
    parallel: bool = True,
) -> Bins:
    data = feature.collect()
    names = [c for c in data.columns if c not in (target, weight)]
    if not names:
        raise ValueError(f"the frame has no feature columns besides target={target!r} and weight={weight!r}")
    prepared = [_prepare(data[name], None if target is None else data[target], special_values,
                         None if weight is None else data[weight]) for name in names]
    if parallel:
        # One thread per core; the pool only starts as many as there are columns.
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
            fitted = list(pool.map(partial(_fit, method), prepared))
    else:
        fitted = [_fit(method, p) for p in prepared]
    return Bins(features={name: _bins(p, f, method, special_values) for name, p, f in zip(names, prepared, fitted)})


@fit_bins.register
def _fit_bins_frame(
    feature: PolarsDataFrame,
    target: str | None = None,
    method: BinningMethod = QuantileBinning(),
    special_values: Sequence[SpecialCode] | None = None,
    weight: str | None = None,
    *,
    parallel: bool = True,
) -> Bins:
    return _fit_bins_lazy(feature.lazy(), target, method, special_values, weight, parallel=parallel)


@fit_bins.register
def _fit_bins_pandas_frame(
    feature: PandasDataFrame,
    target: str | None = None,
    method: BinningMethod = QuantileBinning(),
    special_values: Sequence[SpecialCode] | None = None,
    weight: str | None = None,
    *,
    parallel: bool = True,
) -> Bins:
    return _fit_bins_lazy(pl.from_pandas(feature, nan_to_null=True).lazy(), target, method, special_values, weight,
                          parallel=parallel)


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Prepared:
    """One feature ready for its method: its real values (no null, NaN or special code), with their target and weight."""

    feature: PolarsSeries
    target: PolarsSeries | None
    weight: PolarsSeries | None
    values: PolarsSeries
    fit_target: PolarsSeries | None
    fit_weight: PolarsSeries | None
    numeric: bool


def _prepare(feature: PolarsSeries, target: PolarsSeries | None, special_values: Sequence[SpecialCode] | None,
             weight: PolarsSeries | None) -> _Prepared:
    if weight is not None and not (weight.cast(pl.Float64).is_finite() & (weight >= 0)).fill_null(False).all():
        raise ValueError("weight must be finite and not negative")
    codes = [v.code if isinstance(v, SpecialValue) else v for v in special_values or ()]
    data = pl.DataFrame({"feature": feature,
                         "target": target if target is not None else pl.Series([None] * len(feature), dtype=pl.Int8),
                         "weight": weight if weight is not None else pl.Series([1.0] * len(feature))})
    real = data.filter(pl.col("feature").is_not_null())
    numeric = feature.dtype.is_numeric()
    if numeric:
        real = real.filter(~pl.col("feature").cast(pl.Float64).is_nan())
    if codes:
        kept = [c for c in codes if c is not None and isinstance(c, str) != numeric]
        if kept:
            # polars 2 compares only like with like, so match the codes as Float64 (numeric) or String.
            dtype = pl.Float64 if numeric else pl.String
            real = real.filter(~pl.col("feature").cast(dtype).is_in(pl.Series(kept, dtype=dtype).implode()))
    values = real["feature"]
    if not numeric and values.dtype != pl.String:
        values = values.cast(pl.String)
    return _Prepared(feature, target, weight, values, real["target"] if target is not None else None,
                     real["weight"] if weight is not None else None, numeric)


def _fit(method: BinningMethod, prepared: _Prepared) -> list:
    """The method's cuts, or for a categorical feature its groups of levels: the slow part, run in a thread per column."""
    try:
        if prepared.numeric:
            return method._cuts(prepared.values, prepared.fit_target, prepared.fit_weight)
        return method._groups(prepared.values, prepared.fit_target, prepared.fit_weight)
    except Exception as e:
        e.add_note(f"while fitting the bins of {prepared.feature.name!r}")
        raise


def _bins(prepared: _Prepared, fitted: list, method: BinningMethod,
          special_values: Sequence[SpecialCode] | None) -> FeatureBins:
    """The `FeatureBins` of the method's cuts or groups, with the WOE of every bin when there is a target."""
    build = FeatureBins.from_cuts if prepared.numeric else FeatureBins.from_categories
    bins = build(fitted, special_values, labels=getattr(method, "labels", None), feature=prepared.feature.name)
    if prepared.target is None:
        return bins

    from decikit.analytics.metrics import iv_table  # here, not at the top: metrics imports binning

    table = iv_table(prepared.feature, prepared.target, bins, prepared.weight)
    return bins.with_woe(table["woe"].to_list())
