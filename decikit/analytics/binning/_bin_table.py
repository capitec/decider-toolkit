from collections.abc import Mapping, Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.binning._apply_bins import apply_bins
from decikit.types.bins import Bins
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

LAPLACE_ADJUSTMENT: float = 0.5
"""Count added to every good/bad tally so empty bins still yield a finite WOE."""

BinsLike = Bins | Sequence[int | float]


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def bin_table(
    feature: PolarsSeries,
    target: PolarsSeries,
    bins: BinsLike,
    weight: PolarsSeries | None = None,
) -> PolarsDataFrame:
    """
    Compute a per-bin table of counts, shares, bad rate, Weight of Evidence (WOE) and
    Information Value (IV).

    Matches every value of the feature to its bin, as ``apply_bins`` does, and counts
    the goods and bads of each bin against a binary target. Given a frame of features
    and a dict of ``Bins``, it returns one long table with a ``feature`` column, so no
    loop over features is needed.

    Parameters
    ----------
    feature : PolarsSeries | PandasSeries | PolarsDataFrame | PolarsLazyFrame | PandasDataFrame
        The feature to evaluate, or a frame of features when ``bins`` is a dict.
    target : PolarsSeries | PandasSeries | str
        Binary target where 1 = event (bad/default) and 0 = non-event
        (good/non-default), on the sample being evaluated. With a frame, the name of
        its target column. Rows with a missing target are left out.
    bins : Bins | list[float] | dict[str, Bins]
        Fitted bins, or a plain cut list for quick use, e.g. ``[0, 2.5, 5]`` gives
        ``(-inf, 0], (0, 2.5], (2.5, 5], (5, inf]`` and a ``missing`` bin. With a frame,
        a dict of bins by feature name.
    weight : PolarsSeries | PandasSeries | str | None, default=None
        Row weight, such as the weight ``downsample`` adds; counts are then sums of
        weights. With a frame, the name of its weight column.

    Returns
    -------
    PolarsDataFrame | PandasDataFrame
        A DataFrame of the same framework as the inputs, one row per bin of ``bins``
        in bin order, empty bins included, with columns ``bin`` (an Enum of the bin
        labels), ``count``, ``count_share``, ``goods``, ``bads``, ``bad_rate``,
        ``woe`` and ``iv``; with a dict of bins, ``feature`` first.

    Notes
    -----
    The WOE of a bin is ``ln(dist_good / dist_bad)``, smoothed by adding 0.5 to each
    bin's goods and bads and to each total:

        woe = ln(((goods + 0.5) / (total_goods + 0.5)) / ((bads + 0.5) / (total_bads + 0.5)))
        iv  = woe * (goods / total_goods - bads / total_bads)

    so a positive WOE means mostly goods. The shares in ``iv`` are not smoothed. An
    empty bin has a WOE of 0, so a value that falls in it later scores neutral. The
    Information Value of the feature is the sum of ``iv``; see ``iv``.

    With a weight, the 0.5 is half a row of the class's typical weight (the sum of
    its squared weights over the sum of its weights), so only the weights' ratios
    matter: equal weights give the unweighted table, and so does a weight that is
    the same for every good and the same for every bad, such as one that undoes
    down-sampling of the goods.

    Changed from Credit Crate: was ``iv_table``. ``special_values`` travels inside
    ``bins``; missing values have their own ``missing`` bin instead of a null bin;
    every bin is reported, empty ones included; and ``count``, ``count_share`` and
    ``bad_rate`` are added.

    Examples
    --------
    Using Polars:

    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "credit_score": [580, 620, 680, 720, 750, 800],
    ...     "default_rate": [1, 1, 0, 0, 0, 0],
    ... })
    >>> bin_table(df["credit_score"], df["default_rate"], bins=[600, 650, 700, 750])
    shape: (6, 8)
    ┌─────────────┬───────┬─────────────┬───────┬──────┬──────────┬───────────┬──────────┐
    │ bin         ┆ count ┆ count_share ┆ goods ┆ bads ┆ bad_rate ┆ woe       ┆ iv       │
    │ ---         ┆ ---   ┆ ---         ┆ ---   ┆ ---  ┆ ---      ┆ ---       ┆ ---      │
    │ enum        ┆ i64   ┆ f64         ┆ i64   ┆ i64  ┆ f64      ┆ f64       ┆ f64      │
    ╞═════════════╪═══════╪═════════════╪═══════╪══════╪══════════╪═══════════╪══════════╡
    │ (-inf, 600] ┆ 1     ┆ 0.166667    ┆ 0     ┆ 1    ┆ 1.0      ┆ -1.686399 ┆ 0.843199 │
    │ (600, 650]  ┆ 1     ┆ 0.166667    ┆ 0     ┆ 1    ┆ 1.0      ┆ -1.686399 ┆ 0.843199 │
    │ (650, 700]  ┆ 1     ┆ 0.166667    ┆ 1     ┆ 0    ┆ 0.0      ┆ 0.510826  ┆ 0.127706 │
    │ (700, 750]  ┆ 2     ┆ 0.333333    ┆ 2     ┆ 0    ┆ 0.0      ┆ 1.021651  ┆ 0.510826 │
    │ (750, inf]  ┆ 1     ┆ 0.166667    ┆ 1     ┆ 0    ┆ 0.0      ┆ 0.510826  ┆ 0.127706 │
    │ missing     ┆ 0     ┆ 0.0         ┆ 0     ┆ 0    ┆ null     ┆ 0.0       ┆ 0.0      │
    └─────────────┴───────┴─────────────┴───────┴──────┴──────────┴───────────┴──────────┘

    For every feature of a frame at once:

    >>> bins = fit_binning(train, target="bad")              # dict[str, Bins]
    >>> bin_table(test, target="bad", bins=bins)              # feature × bin
    """
    bins = _as_bins(bins, feature.name)
    columns = {"index": apply_bins(feature, bins, to="index"), "target": target}
    if weight is not None:
        columns["weight"] = weight
    return _table(pl.LazyFrame(columns), bins, weight is not None).collect()


@bin_table.register
def _bin_table_pandas(
    feature: PandasSeries,
    target: PandasSeries,
    bins: BinsLike,
    weight: PandasSeries | None = None,
) -> PandasDataFrame:
    return bin_table(
        series_from_pandas(feature, "feature"), series_from_pandas(target, "target"), bins,
        None if weight is None else series_from_pandas(weight, "weight"),
    ).to_pandas()


@bin_table.register
def _bin_table_lazy(
    feature: PolarsLazyFrame,
    target: str,
    bins: Mapping[str, Bins],
    weight: str | None = None,
) -> PolarsDataFrame:
    selected = [target, *bins, *([weight] if weight is not None else [])]
    data = feature.select(selected).collect()
    tables = [
        bin_table(data[name], data[target], b, None if weight is None else data[weight])
        .select(pl.lit(name).alias("feature"), pl.all().exclude("bin"), pl.col("bin").cast(pl.String))
        .select("feature", "bin", pl.all().exclude("feature", "bin"))
        for name, b in bins.items()
    ]
    return pl.concat(tables, how="vertical_relaxed")


@bin_table.register
def _bin_table_frame(
    feature: PolarsDataFrame,
    target: str,
    bins: Mapping[str, Bins],
    weight: str | None = None,
) -> PolarsDataFrame:
    return _bin_table_lazy(feature.lazy(), target, bins, weight)


@bin_table.register
def _bin_table_pandas_frame(
    feature: PandasDataFrame,
    target: str,
    bins: Mapping[str, Bins],
    weight: str | None = None,
) -> PandasDataFrame:
    return _bin_table_lazy(pl.from_pandas(feature).lazy(), target, bins, weight).to_pandas()


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _as_bins(bins: BinsLike, feature: str | None = None) -> Bins:
    """`bins` as `Bins`: a plain cut list becomes `Bins.from_cuts`."""
    if isinstance(bins, Bins):
        return bins
    if isinstance(bins, Mapping):
        raise TypeError("a dict of Bins needs a frame of features and the target's column name, "
                        "e.g. bin_table(df, target='bad', bins=bins)")
    return Bins.from_cuts(list(bins), feature=feature)


def _table(data: pl.LazyFrame, bins: Bins, weighted: bool) -> pl.LazyFrame:
    """The bin table of a frame of `index` (bin position), `target` and optionally `weight`."""
    w = pl.col("weight").cast(pl.Float64) if weighted else pl.lit(1, dtype=pl.Int64)
    good, bad = pl.col("target") == 0, pl.col("target") == 1
    counts = (
        data.filter(pl.col("target").is_not_null())
        .group_by("index")
        .agg(goods=(w * good).sum(), bads=(w * bad).sum(),
             goods_sq=(w * w * good).sum(), bads_sq=(w * w * bad).sum())
    )
    zero = pl.lit(0.0 if weighted else 0)
    goods, bads = pl.col("goods"), pl.col("bads")
    total_goods, total_bads = goods.sum(), bads.sum()
    smooth_goods = LAPLACE_ADJUSTMENT * (pl.col("goods_sq").sum() / total_goods).fill_nan(1.0)
    smooth_bads = LAPLACE_ADJUSTMENT * (pl.col("bads_sq").sum() / total_bads).fill_nan(1.0)
    woe = (((goods + smooth_goods) / (total_goods + smooth_goods))
           / ((bads + smooth_bads) / (total_bads + smooth_bads))).log()
    every_bin = pl.LazyFrame({"index": pl.Series(range(len(bins.bins)), dtype=pl.UInt32),
                              "bin": pl.Series(bins.labels, dtype=pl.Enum(bins.labels))})
    return (
        every_bin.join(counts, on="index", how="left")
        .sort("index")
        .with_columns(goods.fill_null(zero), bads.fill_null(zero))
        .with_columns(count=goods + bads)
        .with_columns(
            count_share=pl.col("count") / pl.col("count").sum(),
            bad_rate=pl.when(pl.col("count") > 0).then(bads / pl.col("count")),
            # An empty bin is neutral: its smoothed WOE would depend on the totals alone.
            woe=pl.when(pl.col("count") > 0).then(woe).otherwise(0.0),
        )
        .with_columns(iv=pl.col("woe") * (goods / total_goods - bads / total_bads))
        .select("bin", "count", "count_share", "goods", "bads", "bad_rate", "woe", "iv")
    )
