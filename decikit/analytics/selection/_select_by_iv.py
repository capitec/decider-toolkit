from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.selection._screen import (
    ColumnLike, passes, resolve_target, resolve_weight, score_frame, unscored)
from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def select_by_iv(
    data: PolarsLazyFrame,
    target: ColumnLike,
    min_iv: int | float = 0.02,
    max_iv: int | float | None = None,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    keep: Sequence[str] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsLazyFrame:
    """
    Keep the features that carry enough signal about the target, by Information Value.

    A first pass over a wide feature set: it drops the columns that cannot help a model
    before any effort goes into binning or fitting. Information Value is read against
    the usual bands:

    | IV | Reading |
    | --- | --- |
    | below 0.02 | not predictive, safe to drop |
    | 0.02 to 0.1 | weak |
    | 0.1 to 0.3 | medium |
    | 0.3 to 0.5 | strong |
    | above 0.5 | suspiciously strong, check for target leakage |

    A very high IV usually means the feature encodes the answer rather than predicting
    it, so an upper bound is available through ``max_iv``.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The candidate features, including the target column when ``target`` is a name.
    target : str | PolarsSeries | PandasSeries
        The 0/1 target, where 1 = event (bad/default) and 0 = non-event (good/non-default).
        A name refers to a column of ``data``; a Series needs one value per row.
    min_iv : float, default=0.02
        Lowest IV a feature may have and be kept (inclusive).
    max_iv : float | None, default=None
        Highest IV a feature may have and be kept (inclusive). ``None`` for no upper bound.
    n_bins : int, default=10
        Number of quantile bins the IV is computed on.
    special_values : list[float | str] | None, default=None
        Sentinel codes put in their own bins.
    keep : list[str] | None, default=None
        Columns never dropped and never scored (identifiers, dates).
    weight : str | PolarsSeries | PandasSeries | None, default=None
        Row weight, by column name or as a Series.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        ``data`` with the weak features removed, of the same type, columns in their
        original order. A pandas frame keeps its dtypes and index.

    Notes
    -----
    The scores are those of ``feature_scores``. The target and weight columns, when
    named, are not scored and stay in the result, as do the ``keep`` columns. A feature
    whose IV is null, NaN or infinite, for example an all-missing column or a target of
    a single class, is dropped. A column of a type that cannot be binned, such as a date,
    is passed through unscored, as the ``keep`` columns are. A LazyFrame is collected to score the
    features; the result is a LazyFrame selecting the kept columns.

    Changed from Credit Crate: was ``filter_iv``. ``bin_cuts`` is dropped, ``bin_count``
    is ``n_bins``, the IV uses ``fit_bins`` with missing in its own bin, categorical
    features are scored instead of passed through, and ``weight`` and LazyFrame input are
    new.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "account_id": list(range(1, 13)),
    ...     "income": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ...     "noise": [5, 1, 4, 2, 6, 3, 5, 1, 4, 2, 6, 3],
    ...     "bad": [1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0],
    ... })
    >>> select_by_iv(df, "bad", min_iv=0.5, n_bins=2, keep=["account_id"]).columns
    ['account_id', 'income', 'bad']
    """
    frame = data.collect()
    target_series, target_names = resolve_target(frame, target)
    weight_series, weight_names = resolve_weight(frame, weight)
    protected = {*target_names, *weight_names, *(keep or ())}
    protected |= unscored(frame, [c for c in frame.columns if c not in protected], "iv")
    features = [c for c in frame.columns if c not in protected]
    scores = score_frame(frame, features, target_series, weight_series, None, None, None, None,
                         n_bins, special_values, metrics=("iv",))
    passed = {row["feature"] for row in scores.iter_rows(named=True) if passes(row["iv"], min_iv, max_iv)}
    return data.select([c for c in frame.columns if c in protected or c in passed])


@select_by_iv.register
def _select_by_iv_frame(
    data: PolarsDataFrame,
    target: ColumnLike,
    min_iv: int | float = 0.02,
    max_iv: int | float | None = None,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    keep: Sequence[str] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsDataFrame:
    return select_by_iv(data.lazy(), target, min_iv, max_iv, n_bins, special_values, keep, weight).collect()


@select_by_iv.register
def _select_by_iv_pandas(
    data: PandasDataFrame,
    target: ColumnLike,
    min_iv: int | float = 0.02,
    max_iv: int | float | None = None,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    keep: Sequence[str] | None = None,
    weight: ColumnLike | None = None,
) -> PandasDataFrame:
    kept = select_by_iv(pl.from_pandas(data).lazy(), target, min_iv, max_iv, n_bins, special_values, keep,
                        weight).collect_schema().names()
    return data[kept]
