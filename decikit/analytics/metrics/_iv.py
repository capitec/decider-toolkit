from collections.abc import Sequence

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.metrics._iv_table import iv_table
from decikit.types.bins import FeatureBins
from decikit.types.data_frame import PandasSeries, PolarsSeries


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def iv(
    feature: PolarsSeries,
    target: PolarsSeries,
    bins: FeatureBins | Sequence[int | float],
    weight: PolarsSeries | None = None,
) -> float:
    """
    Measure how much a binned feature tells about the target: its Information Value.

    The sum of the per-bin ``iv`` column of ``iv_table``, so ``iv`` pairs with
    ``iv_table`` the way ``psi`` pairs with ``psi_table``. As a rule of thumb: below
    0.02 the feature is not predictive, 0.02 to 0.1 weak, 0.1 to 0.3 medium, 0.3 to 0.5
    strong, and above 0.5 suspiciously strong (check for target leakage).

    Parameters
    ----------
    feature : PolarsSeries | PandasSeries
        The feature.
    target : PolarsSeries | PandasSeries
        The 0/1 target, where 1 = event (bad/default) and 0 = non-event (good).
    bins : FeatureBins | list[float]
        Fitted bins, or a plain cut list for quick use.
    weight : PolarsSeries | PandasSeries | None, default=None
        Row weight.

    Returns
    -------
    float
        The Information Value. For a feature with almost no information and few
        bads it can come out slightly below 0, as the WOE is smoothed and the shares
        it is multiplied by are not.

    Notes
    -----
    Missing values have their own bin, so a missing share that differs between goods
    and bads adds to the IV. The WOE in each bin's term is smoothed as in
    ``iv_table``.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "credit_score": [580, 620, 680, 720, 750, 800],
    ...     "default_rate": [1, 1, 0, 0, 0, 0],
    ... })
    >>> round(iv(df["credit_score"], df["default_rate"], [600, 650, 700, 750]), 6)
    2.452637
    """
    return float(iv_table(feature, target, bins, weight)["iv"].sum())


@iv.register
def _iv_pandas(
    feature: PandasSeries,
    target: PandasSeries,
    bins: FeatureBins | Sequence[int | float],
    weight: PandasSeries | None = None,
) -> float:
    return iv(
        series_from_pandas(feature, "feature"),
        series_from_pandas(target, "target"),
        bins,
        None if weight is None else series_from_pandas(weight, "weight"),
    )
