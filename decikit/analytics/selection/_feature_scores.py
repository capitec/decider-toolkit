from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.selection._screen import ColumnLike, FrameLike, scores
from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def feature_scores(
    data: PolarsLazyFrame,
    target: ColumnLike,
    baseline: FrameLike | None = None,
    current: FrameLike | None = None,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsDataFrame:
    """
    Score every feature of a frame by Information Value, Gini, PSI and missing share.

    One report to rank and screen a wide feature set. The ``select_by_*`` functions are
    thin filters over it, so a threshold chosen from this table keeps the same features
    there.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Frame of candidate features, including the target column when ``target`` is a
        name.
    target : str | PolarsSeries | PandasSeries
        The 0/1 target, where 1 = event (bad/default) and 0 = non-event (good/non-default).
        A name refers to a column of ``data``; a Series needs one value per row.
    baseline : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame | None, default=None
        Reference population for the PSI. Defaults to ``data``.
    current : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame | None, default=None
        Comparison population for the PSI. The ``psi`` column is only filled when it is
        given.
    n_bins : int, default=10
        Number of quantile bins used for the IV and the PSI.
    special_values : list[float | str] | None, default=None
        Sentinel codes put in their own bins.
    weight : str | PolarsSeries | PandasSeries | None, default=None
        Row weight of ``data``, by column name or as a Series.

    Returns
    -------
    PolarsDataFrame | PandasDataFrame
        One row per feature, in column order, with columns ``feature``, ``iv``, ``gini``,
        ``psi`` and ``missing_share``; pandas for a pandas ``data``. A score that cannot
        be computed is null.

    Notes
    -----
    The target, when named, and the weight column, when named, are not features and are
    left out. A Series target or weight whose name is also a column of ``data`` leaves
    that column out as well.

    ``iv`` is the Information Value on quantile bins fitted to the feature
    (``fit_bins`` with ``QuantileBinning(n_bins)``), with missing values in their own
    bin. Numeric, string, categorical, enum and boolean features are scored; other types
    (dates, for one) get a null ``iv``. ``gini`` is the absolute Gini of the feature
    against the target, with rows of a missing feature dropped. It is only computed for
    numeric features and is null for the others. ``missing_share`` is the share of null
    and NaN values, between 0 and 1.

    ``psi`` compares ``current`` with ``baseline`` (``data`` when not given), on bins
    fitted to the baseline feature. A feature absent from ``baseline`` or ``current`` has
    a null ``psi``. ``weight`` weights ``iv``, ``gini`` and ``missing_share`` on
    ``data``; the ``psi`` is unweighted. ``select_by_psi`` takes a weight for each of
    its two frames.

    Changed from Credit Crate: new; it gathers the metric code of ``filter_iv``,
    ``filter_gini`` and ``filter_psi``. Categorical features are scored instead of
    passed through, the IV uses ``fit_bins`` and ``iv`` (missing in its own bin) and
    ``weight`` is new.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "income": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    ...     "age": [30, None, 41, 22, 35, 50, None, 28, 60, 45],
    ...     "bad": [1, 1, 1, 0, 1, 0, 0, 0, 0, 0],
    ... })
    >>> feature_scores(df, "bad", n_bins=2)
    shape: (2, 5)
    ┌─────────┬──────────┬──────────┬──────┬───────────────┐
    │ feature ┆ iv       ┆ gini     ┆ psi  ┆ missing_share │
    │ ---     ┆ ---      ┆ ---      ┆ ---  ┆ ---           │
    │ str     ┆ f64      ┆ f64      ┆ f64  ┆ f64           │
    ╞═════════╪══════════╪══════════╪══════╪═══════════════╡
    │ income  ┆ 1.856674 ┆ 0.916667 ┆ null ┆ 0.0           │
    │ age     ┆ 1.113152 ┆ 0.2      ┆ null ┆ 0.2           │
    └─────────┴──────────┴──────────┴──────┴───────────────┘
    """
    frame = data.collect()
    return scores(frame, target, weight, baseline, current, n_bins, special_values)


@feature_scores.register
def _feature_scores_frame(
    data: PolarsDataFrame,
    target: ColumnLike,
    baseline: FrameLike | None = None,
    current: FrameLike | None = None,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsDataFrame:
    return feature_scores(data.lazy(), target, baseline, current, n_bins, special_values, weight)


@feature_scores.register
def _feature_scores_pandas(
    data: PandasDataFrame,
    target: ColumnLike,
    baseline: FrameLike | None = None,
    current: FrameLike | None = None,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    weight: ColumnLike | None = None,
) -> PandasDataFrame:
    return feature_scores(pl.from_pandas(data).lazy(), target, baseline, current, n_bins, special_values,
                          weight).to_pandas()
