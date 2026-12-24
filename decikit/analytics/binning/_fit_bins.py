from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.binning._bin_table import bin_table
from decikit.analytics.binning._methods import BinningMethod, QuantileBinning
from decikit.types.bins import Bins, SpecialCode
from decikit.types.data_frame import PandasSeries, PolarsSeries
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
) -> Bins:
    """
    Fit the bins of one feature on development data, with a labelled missing bin,
    a bin per special value and the WOE of every bin.

    The method object decides the cuts (or, for a categorical feature, the groups of
    levels) from the feature's real values: nulls, NaN and the special values are
    taken out first, so they never distort the cuts, and each gets a bin of its own.
    Given a target, every bin's WOE is set from ``bin_table`` on the same data, so
    the result can be passed straight to ``apply_bins``.

    Parameters
    ----------
    feature : PolarsSeries | PandasSeries
        Feature to bin. A numeric feature gets interval bins; a String, Categorical,
        Enum or Boolean one gets groups of levels.
    target : PolarsSeries | PandasSeries | None, default=None
        Binary target (1 = bad, 0 = good) aligned to ``feature``. Required for
        ``OptimalBinning``; used for the WOE with every method. Without it the bins
        have no WOE.
    method : QuantileBinning | ManualBinning | OptimalBinning, default=QuantileBinning()
        Binning method object with its own settings.
    special_values : list[int | float | str | SpecialValue] | None, default=None
        Sentinel codes (e.g. ``-999`` for "no bureau hit") that are not real
        measurements. Each gets its own bin, matched exactly, whatever the method.
    weight : PolarsSeries | PandasSeries | None, default=None
        Row weight, used by the method and for the WOE. A missing, NaN, negative or
        infinite weight raises a ``ValueError``.

    Returns
    -------
    Bins
        Fitted, serialisable bins for the feature, named after it: the interval bins
        (or groups) in order, one bin per special value, and the ``missing`` bin.

    Notes
    -----
    Changed from Credit Crate: was ``find_bin_buckets``. ``strategy``, ``bin_count``
    and ``config`` collapse into one ``method`` object, and it returns ``Bins``
    instead of a bare cut list, so the binning can be applied to any sample without
    the target.

    Examples
    --------
    >>> import polars as pl
    >>> feature = pl.Series("variable", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    >>> target = pl.Series("label", [0, 0, 1, 0, 1, 0, 1, 1, 1, 1])
    >>> bins = fit_bins(feature, target, method=QuantileBinning(5))
    >>> bins.labels
    ('(-inf, 3]', '(3, 5]', '(5, 6]', '(6, 8]', '(8, inf]', 'missing')
    >>> [round(b.woe, 3) for b in bins.bins]
    [0.879, 0.368, 1.466, -1.242, -1.242, 0.0]
    """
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
    fit_target = real["target"] if target is not None else None
    fit_weight = real["weight"] if weight is not None else None
    labels = getattr(method, "labels", None)
    if numeric:
        bins = Bins.from_cuts(method._cuts(values, fit_target, fit_weight), special_values,
                              labels=labels, feature=feature.name)
    else:
        levels = values.cast(pl.String) if not values.dtype == pl.String else values
        groups = _text_groups(method._groups(levels, fit_target, fit_weight), feature)
        bins = Bins.from_categories(groups, special_values, labels=labels, feature=feature.name)
    if target is None:
        return bins
    table = bin_table(feature, target, bins, weight)
    return bins.with_woe(table["woe"].to_list())


@fit_bins.register
def _fit_bins_pandas(
    feature: PandasSeries,
    target: PandasSeries | None = None,
    method: BinningMethod = QuantileBinning(),
    special_values: Sequence[SpecialCode] | None = None,
    weight: PandasSeries | None = None,
) -> Bins:
    return fit_bins(
        series_from_pandas(feature, "feature"),
        None if target is None else series_from_pandas(target, "target"),
        method,
        special_values,
        None if weight is None else series_from_pandas(weight, "weight"),
    )


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _text_groups(groups: list, feature: pl.Series) -> list:
    """The groups with every level as the text the column is matched as; a level it can never match is refused."""
    if feature.dtype == pl.Null:
        return groups
    split = [(g,) if isinstance(g, (str, int, float)) else tuple(g) for g in groups]
    if feature.dtype == pl.Boolean:
        split = [tuple(str(c).lower() if isinstance(c, bool) else c for c in g) for g in split]
        matches, needed = all(c in ("true", "false") for g in split for c in g), "True and False"
    else:
        matches, needed = all(isinstance(c, str) for g in split for c in g), "text levels"
    if not matches:
        raise TypeError(f"{feature.name!r} is {feature.dtype.base_type()}; "
                        f"ManualBinning needs groups of {needed} for it, not {groups!r}")
    return split
