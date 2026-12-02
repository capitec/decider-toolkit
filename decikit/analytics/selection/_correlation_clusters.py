from collections.abc import Mapping

import numpy as np
import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.selection._screen import ColumnLike, resolve_weight
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def correlation_clusters(
    data: PolarsLazyFrame,
    min_correlation: int | float = 0.7,
    method: str = "pearson",
    scores: Mapping[str, int | float] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsDataFrame:
    """
    Group strongly correlated features into clusters and mark the best member of each.

    Features that move together add little independent signal to a model and can make it
    unstable. This scans every pair of features, links the pairs whose absolute
    correlation reaches ``min_correlation``, and collects the linked features into
    clusters. From each cluster keep one representative and drop the rest; given
    ``scores`` the best one is marked.

    Linking is transitive. If ``A`` is correlated with ``B`` and ``B`` with ``C``, then
    ``A``, ``B`` and ``C`` share a cluster even when ``A`` and ``C`` are below the
    threshold. The correlation is compared in absolute value, so strong negative
    relationships group together as strong positive ones do.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Frame of numeric features. Drop identifiers, dates and the target first.
    min_correlation : float, default=0.7
        Absolute correlation from which two features are linked (inclusive). Higher
        values give fewer, tighter clusters.
    method : str, default="pearson"
        Pearson measures linear association; Spearman is the Pearson correlation of the
        ranks, so it measures monotonic association and is robust to outliers.
    scores : dict[str, float] | None, default=None
        Score per feature, such as the ``iv`` column of ``feature_scores``, used to mark
        the best member of each cluster. A feature without a score ranks last.
    weight : str | PolarsSeries | PandasSeries | None, default=None
        Row weight, by column name or as a Series. A named weight column is not a
        feature.

    Returns
    -------
    PolarsDataFrame | PandasDataFrame
        One row per clustered feature, ordered by cluster and then by column order, with
        columns ``feature``, ``cluster`` (1-based, numbered in the order of each
        cluster's first feature in ``data``) and, when ``scores`` are given, ``is_best``
        (the highest score of its cluster; a tie goes to the first column). Features
        correlated with no other feature are left out. Pandas for a pandas ``data``.

    Raises
    ------
    ValueError
        If a feature is not numeric, if ``method`` is not ``"pearson"`` or
        ``"spearman"``, or if ``weight`` does not have one value per row.

    Notes
    -----
    Rows with a missing value (null or NaN) in any feature, or a missing weight, are
    dropped before the correlations are computed, so every pair is measured on the same
    rows. A constant feature has no correlation and joins no cluster. With a weight the
    covariance is weighted; for Spearman the ranks are taken first (ties share their
    average rank, unweighted) and then correlated with the weights.

    Changed from Credit Crate: was ``corr_cluster``, moved from featurisation, with
    ``threshold`` renamed ``min_correlation``. A pair is linked at ``|r| >= min_correlation``
    instead of ``>``. Correlations are computed with numpy and the components found with
    union-find, so scipy is not needed. Spearman, ``scores`` and ``weight`` are new, and
    rows with a missing value are dropped instead of making every correlation NaN.

    Examples
    --------
    >>> import polars as pl
    >>> features = pl.DataFrame({
    ...     "income": [100.0, 200, 300, 400, 500],
    ...     "salary": [101.0, 199, 305, 402, 498],
    ...     "age": [45.0, 32, 58, 25, 60],
    ...     "tenure": [46.0, 31, 59, 24, 61],
    ...     "region": [1.0, 4, 2, 5, 3],
    ... })
    >>> correlation_clusters(features, min_correlation=0.7)
    shape: (4, 2)
    ┌─────────┬─────────┐
    │ feature ┆ cluster │
    │ ---     ┆ ---     │
    │ str     ┆ i64     │
    ╞═════════╪═════════╡
    │ income  ┆ 1       │
    │ salary  ┆ 1       │
    │ age     ┆ 2       │
    │ tenure  ┆ 2       │
    └─────────┴─────────┘

    Here ``income``/``salary`` and ``age``/``tenure`` each form a correlated pair, while
    ``region`` correlates with nothing and is left out. To mark the best of each pair:

    >>> correlation_clusters(features, scores={"income": 0.1, "salary": 0.3, "age": 0.2, "tenure": 0.05})
    shape: (4, 3)
    ┌─────────┬─────────┬─────────┐
    │ feature ┆ cluster ┆ is_best │
    │ ---     ┆ ---     ┆ ---     │
    │ str     ┆ i64     ┆ bool    │
    ╞═════════╪═════════╪═════════╡
    │ income  ┆ 1       ┆ false   │
    │ salary  ┆ 1       ┆ true    │
    │ age     ┆ 2       ┆ true    │
    │ tenure  ┆ 2       ┆ false   │
    └─────────┴─────────┴─────────┘
    """
    if method not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman', not {method!r}.")
    frame = data.collect()
    weight_series, weight_names = resolve_weight(frame, weight)
    names = [c for c in frame.columns if c not in weight_names]
    for name in names:
        if not frame.schema[name].is_numeric():
            raise ValueError(f"Feature '{name}' is {frame.schema[name]}, not numeric; "
                             "correlation_clusters needs numeric features.")
    values = frame.select(pl.col(names).cast(pl.Float64).fill_nan(None))
    keep_rows = values.select(pl.all_horizontal(pl.all().is_not_null())).to_series()
    if weight_series is not None:
        keep_rows = keep_rows & (weight_series > 0)
    values = values.filter(keep_rows)
    if method == "spearman":
        values = values.select(pl.all().rank("average"))
    w = None if weight_series is None else weight_series.filter(keep_rows).to_numpy()
    corr = _correlation(values.to_numpy(), w)
    return _clusters(names, corr, min_correlation, scores)


@correlation_clusters.register
def _correlation_clusters_frame(
    data: PolarsDataFrame,
    min_correlation: int | float = 0.7,
    method: str = "pearson",
    scores: Mapping[str, int | float] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsDataFrame:
    return correlation_clusters(data.lazy(), min_correlation, method, scores, weight)


@correlation_clusters.register
def _correlation_clusters_pandas(
    data: PandasDataFrame,
    min_correlation: int | float = 0.7,
    method: str = "pearson",
    scores: Mapping[str, int | float] | None = None,
    weight: ColumnLike | None = None,
) -> PandasDataFrame:
    return correlation_clusters(pl.from_pandas(data).lazy(), min_correlation, method, scores, weight).to_pandas()


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _correlation(x: np.ndarray, weight: np.ndarray | None) -> np.ndarray:
    """Weighted Pearson correlation matrix of the columns of `x`; NaN where a column is constant."""
    n, k = x.shape
    if n < 2:
        return np.full((k, k), np.nan)
    w = np.ones(n) if weight is None else weight
    centred = x - (w @ x) / w.sum()
    cov = (centred * w[:, None]).T @ centred / w.sum()
    sd = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(sd, sd)
    # A constant column has a variance of zero up to rounding.
    constant = sd <= 1e-12 * np.maximum(np.abs(x).max(axis=0), 1.0)
    corr[constant, :] = np.nan
    corr[:, constant] = np.nan
    return corr


def _clusters(names: list[str], corr: np.ndarray, min_correlation: float,
              scores: Mapping[str, int | float] | None) -> pl.DataFrame:
    """Connected components of the features linked at `|r| >= min_correlation`, as a report."""
    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # A tolerance for rounding, so that perfectly correlated features reach a threshold of 1.
    with np.errstate(invalid="ignore"):
        rows, cols = np.where(np.triu(np.abs(corr) >= min_correlation - 1e-12, k=1))
    for i, j in zip(rows, cols):
        # The smaller index becomes the root, so a component is labelled by its first column.
        a, b = sorted((find(i), find(j)))
        parent[b] = a
    groups: dict[int, list[int]] = {}
    for i in range(len(names)):
        groups.setdefault(find(i), []).append(i)
    clusters = [members for members in groups.values() if len(members) > 1]
    feature = [names[i] for members in clusters for i in members]
    cluster = [number for number, members in enumerate(clusters, 1) for _ in members]
    result = pl.DataFrame({"feature": pl.Series(feature, dtype=pl.String), "cluster": pl.Series(cluster, dtype=pl.Int64)})
    if scores is None:
        return result
    best = {members[int(np.argmax([_rank(scores.get(names[i])) for i in members]))] for members in clusters}
    return result.with_columns(is_best=pl.Series([names.index(f) in best for f in feature], dtype=pl.Boolean))


def _rank(score: int | float | None) -> float:
    """A score as a sortable number: a missing or NaN score ranks below every other."""
    return -np.inf if score is None or np.isnan(score) else float(score)
