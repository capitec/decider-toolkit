from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.metrics._psi_table import BinsLike, psi_table
from decikit.types.data_frame import PandasSeries, PolarsSeries


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def psi(
    baseline: PolarsSeries,
    current: PolarsSeries,
    bins: BinsLike | None = None,
    baseline_weight: PolarsSeries | None = None,
    current_weight: PolarsSeries | None = None,
) -> float:
    """
    Measure how much a feature's distribution has shifted between two populations.

    Computes the overall Population Stability Index (PSI): the sum of the per-bin
    contributions produced by ``psi_table``. Both the baseline and current populations
    are cut into the same bins, and the divergence of their bin shares is summed into a
    single number. No target is needed; PSI only compares distributions.

    As a rule of thumb: below 0.10 the population is stable, 0.10 to 0.25 is a moderate
    shift, and above 0.25 is a major shift worth investigating.

    Parameters
    ----------
    baseline : PolarsSeries | PandasSeries
        The reference population, typically the feature's values at model build time,
        or an earlier period to compare against.
    current : PolarsSeries | PandasSeries
        The comparison population, such as a recent or out-of-time sample. It may
        differ in length from ``baseline``.
    bins : FeatureBins | list[float] | None, default=None
        The bins to compare on: fitted ``FeatureBins`` or interior cut points. Defaults to the
        deciles of ``baseline``. See ``psi_table``.
    baseline_weight : PolarsSeries | PandasSeries | None, default=None
        Row weight of ``baseline``.
    current_weight : PolarsSeries | PandasSeries | None, default=None
        Row weight of ``current``.

    Returns
    -------
    float
        The PSI, 0 or more.

    Notes
    -----
    Missing values have their own bin, as in ``psi_table``. For the per-bin breakdown
    behind this number, use ``psi_table``.

    Changed from Credit Crate: ``expected`` / ``actual`` are renamed ``baseline`` /
    ``current``, and ``bins`` is optional. It runs as a Polars LazyFrame query instead
    of the Rust plugin, so it takes Series only (no ``pl.Expr``); the two populations
    may differ in length, and ``baseline_weight`` and ``current_weight`` are new.

    Examples
    --------
    >>> import polars as pl
    >>> baseline = pl.Series("x", [1, 3, 3, 5, 7, 9, 9, 9, 9, 11])
    >>> current = pl.Series("x", [1, 1, 3, 5, 5, 5, 7, 9, 11, 11])
    >>> psi(baseline, current, [2, 4, 6])
    0.439444915467244
    """
    return float(psi_table(baseline, current, bins, baseline_weight, current_weight)["psi"].sum())


@psi.register
def _psi_pandas(
    baseline: PandasSeries,
    current: PandasSeries,
    bins: BinsLike | None = None,
    baseline_weight: PandasSeries | None = None,
    current_weight: PandasSeries | None = None,
) -> float:
    return psi(
        series_from_pandas(baseline, "baseline"),
        series_from_pandas(current, "current"),
        bins,
        None if baseline_weight is None else series_from_pandas(baseline_weight, "baseline_weight"),
        None if current_weight is None else series_from_pandas(current_weight, "current_weight"),
    )
