import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.binning import QuantileBinning, fit_bins
from decikit.analytics.binning._apply_bins import _feature_series
from decikit.types.bins import FeatureBins
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsSeries

MIN_SHARE: float = 0.0001
"""Floor on a bin's share before the log, so an empty bin gives a finite contribution."""

BinsLike = FeatureBins | list[int | float] | tuple[int | float, ...]


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def psi_table(
    baseline: PolarsSeries,
    current: PolarsSeries,
    bins: BinsLike | None = None,
    baseline_weight: PolarsSeries | None = None,
    current_weight: PolarsSeries | None = None,
) -> PolarsDataFrame:
    """
    Build a per-bin Population Stability Index (PSI) report for a feature.

    PSI measures how much a feature's distribution has shifted between a baseline
    population and a current one; no target is needed. Both populations are cut into
    the same bins, the share of records in each bin is compared, and a per-bin
    contribution is returned along with its component parts. Summing the ``psi``
    column gives the overall PSI (see ``psi``).

    The per-bin term is:

    ```text
    (baseline_share - current_share) * ln(baseline_share / current_share)
    ```

    As a rule of thumb the overall PSI reads as: below 0.10 the population is stable,
    0.10 to 0.25 a moderate shift, above 0.25 a major shift worth investigating.

    Parameters
    ----------
    baseline : PolarsSeries | PandasSeries
        The reference population, typically the feature's values at model build
        time, or an earlier period to compare against.
    current : PolarsSeries | PandasSeries
        The comparison population, such as a recent or out-of-time sample. It may
        differ in length from ``baseline``.
    bins : FeatureBins | list[float] | None, default=None
        The bins to compare on: fitted ``FeatureBins``, or interior cut points such as
        ``[2, 4, 6]`` for ``(-inf, 2]``, ``(2, 4]``, ``(4, 6]``, ``(6, inf]``. Defaults
        to the deciles of ``baseline`` (``fit_bins(baseline,
        method=QuantileBinning(10))``). Special values travel inside ``FeatureBins``.
    baseline_weight : PolarsSeries | PandasSeries | None, default=None
        Row weight of ``baseline``.
    current_weight : PolarsSeries | PandasSeries | None, default=None
        Row weight of ``current``. Each population is weighted on its own, so a
        down-sampled baseline can be compared with an unweighted current sample.

    Returns
    -------
    PolarsDataFrame | PandasDataFrame
        A frame of the same kind as the inputs, one row per bin in bin order, with
        columns ``bin`` (an Enum of the bin labels), ``baseline_count``,
        ``current_count``, ``baseline_share``, ``current_share`` and ``psi``.

    Notes
    -----
    Missing values have their own ``missing`` bin, so a change in the missing share
    shows as instability. Shares are floored at ``MIN_SHARE`` (0.0001) before the log,
    without renormalising, so empty bins do not produce infinite contributions.
    Counts are sums of weights when a weight is given.

    Changed from Credit Crate: ``expected`` / ``actual`` are renamed ``baseline`` /
    ``current``, and ``expected_pct`` / ``actual_pct`` ``baseline_share`` /
    ``current_share``; counts are added and ``bins`` is optional. It runs as a Polars
    LazyFrame query instead of the Rust plugin, so it takes Series only. The two
    populations may differ in length, nulls are a bin instead of an error, and
    special values are matched exactly. ``baseline_weight`` and ``current_weight``
    are new.

    Examples
    --------
    >>> import polars as pl
    >>> baseline = pl.Series("x", [1, 3, 3, 5, 7, 9, 9, 9, 9, 11])
    >>> current = pl.Series("x", [1, 1, 3, 5, 5, 5, 7, 9, 11, 11])
    >>> psi_table(baseline, current, [2, 4, 6])
    shape: (5, 6)
    ┌───────────┬────────────────┬───────────────┬────────────────┬───────────────┬──────────┐
    │ bin       ┆ baseline_count ┆ current_count ┆ baseline_share ┆ current_share ┆ psi      │
    │ ---       ┆ ---            ┆ ---           ┆ ---            ┆ ---           ┆ ---      │
    │ enum      ┆ i64            ┆ i64           ┆ f64            ┆ f64           ┆ f64      │
    ╞═══════════╪════════════════╪═══════════════╪════════════════╪═══════════════╪══════════╡
    │ (-inf, 2] ┆ 1              ┆ 2             ┆ 0.1            ┆ 0.2           ┆ 0.069315 │
    │ (2, 4]    ┆ 2              ┆ 1             ┆ 0.2            ┆ 0.1           ┆ 0.069315 │
    │ (4, 6]    ┆ 1              ┆ 3             ┆ 0.1            ┆ 0.3           ┆ 0.219722 │
    │ (6, inf]  ┆ 6              ┆ 4             ┆ 0.6            ┆ 0.4           ┆ 0.081093 │
    │ missing   ┆ 0              ┆ 0             ┆ 0.0001         ┆ 0.0001        ┆ 0.0      │
    └───────────┴────────────────┴───────────────┴────────────────┴───────────────┴──────────┘
    """
    bins = _bins(baseline, bins, baseline_weight)
    every_bin = pl.LazyFrame({"index": pl.Series(range(len(bins.bins)), dtype=pl.UInt32),
                              "bin": pl.Series(bins.labels, dtype=pl.Enum(bins.labels))})
    table = (
        every_bin.join(_counts(baseline, bins, baseline_weight, "baseline_count"), on="index", how="left")
        .join(_counts(current, bins, current_weight, "current_count"), on="index", how="left")
        .sort("index")
        .with_columns(pl.col("baseline_count", "current_count").fill_null(0))
        .with_columns(
            baseline_share=(pl.col("baseline_count") / pl.col("baseline_count").sum()).clip(lower_bound=MIN_SHARE),
            current_share=(pl.col("current_count") / pl.col("current_count").sum()).clip(lower_bound=MIN_SHARE),
        )
        .with_columns(psi=(pl.col("baseline_share") - pl.col("current_share"))
                      * (pl.col("baseline_share") / pl.col("current_share")).log())
        .select("bin", "baseline_count", "current_count", "baseline_share", "current_share", "psi")
    )
    return table.collect()


@psi_table.register
def _psi_table_pandas(
    baseline: PandasSeries,
    current: PandasSeries,
    bins: BinsLike | None = None,
    baseline_weight: PandasSeries | None = None,
    current_weight: PandasSeries | None = None,
) -> PandasDataFrame:
    return psi_table(
        series_from_pandas(baseline, "baseline"),
        series_from_pandas(current, "current"),
        bins,
        None if baseline_weight is None else series_from_pandas(baseline_weight, "baseline_weight"),
        None if current_weight is None else series_from_pandas(current_weight, "current_weight"),
    ).to_pandas()


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _bins(baseline: PolarsSeries, bins: BinsLike | None, weight: PolarsSeries | None) -> FeatureBins:
    if bins is None:
        return next(iter(fit_bins(baseline, method=QuantileBinning(10), weight=weight).values()))
    if isinstance(bins, FeatureBins):
        return bins
    return FeatureBins.from_cuts(list(bins), feature=baseline.name)


def _counts(values: PolarsSeries, bins: FeatureBins, weight: PolarsSeries | None, name: str) -> pl.LazyFrame:
    if weight is not None and len(weight) != len(values):
        raise ValueError(f"{name.removesuffix('_count')} has {len(values)} rows but its weight {len(weight)}")
    index = _feature_series(values, bins, to="index").alias("index")
    if weight is None:
        return pl.LazyFrame({"index": index}).group_by("index").agg(pl.len().cast(pl.Int64).alias(name))
    return (pl.LazyFrame({"index": index, "weight": weight.cast(pl.Float64)})
            .group_by("index").agg(pl.col("weight").fill_null(0.0).sum().alias(name)))
