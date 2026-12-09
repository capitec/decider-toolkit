from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.selection._screen import (
    ColumnLike, passes, resolve_target, resolve_weight, score_frame, unscored)
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def select_by_gini(
    data: PolarsLazyFrame,
    target: ColumnLike,
    min_gini: int | float = 0.05,
    max_gini: int | float | None = None,
    keep: Sequence[str] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsLazyFrame:
    """
    Keep the features that carry enough signal about the target, by Gini.

    Drops the features whose ranking power against the target is too low to help a model.
    The Gini is the absolute value, so a feature that ranks in reverse counts as much as
    one that ranks forward; the model fits the sign. As a rule of thumb, below 0.05 the
    feature is hardly predictive, and a very high Gini may mean the feature leaks the
    target, so ``max_gini`` is available.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The candidate features, including the target column when ``target`` is a name.
    target : str | PolarsSeries | PandasSeries
        The 0/1 target, where 1 = event (bad/default) and 0 = non-event (good/non-default).
        A name refers to a column of ``data``; a Series needs one value per row.
    min_gini : float, default=0.05
        Lowest absolute Gini a feature may have and be kept (inclusive).
    max_gini : float | None, default=None
        Highest absolute Gini a feature may have and be kept (inclusive). ``None`` for no upper bound.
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
    named, are not scored and stay in the result, as do the ``keep`` columns. The Gini
    needs a numeric feature: string, categorical, boolean and other non-numeric columns
    are passed through unscored, as the ``keep`` columns are. A numeric feature whose
    Gini is null, NaN or infinite (for example with a target of a single class) is
    dropped. A LazyFrame is collected to score the features; the result is a LazyFrame
    selecting the kept columns.

    Changed from Credit Crate: was ``filter_gini``. Missing values are dropped inside
    ``gini`` instead of through a paired frame, and ``weight`` and
    LazyFrame input are new.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "account_id": list(range(1, 13)),
    ...     "income": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ...     "noise": [5, 1, 4, 2, 6, 3, 5, 1, 4, 2, 6, 3],
    ...     "bad": [1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0],
    ... })
    >>> select_by_gini(df, "bad", min_gini=0.3, keep=["account_id"]).columns
    ['account_id', 'income', 'bad']
    """
    frame = data.collect()
    target_series, target_names = resolve_target(frame, target)
    weight_series, weight_names = resolve_weight(frame, weight)
    protected = {*target_names, *weight_names, *(keep or ())}
    protected |= unscored(frame, [c for c in frame.columns if c not in protected], "gini")
    features = [c for c in frame.columns if c not in protected]
    scores = score_frame(frame, features, target_series, weight_series, None, None, None, None, 10, None,
                         metrics=("gini",))
    passed = {row["feature"] for row in scores.iter_rows(named=True) if passes(row["gini"], min_gini, max_gini)}
    return data.select([c for c in frame.columns if c in protected or c in passed])


@select_by_gini.register
def _select_by_gini_frame(
    data: PolarsDataFrame,
    target: ColumnLike,
    min_gini: int | float = 0.05,
    max_gini: int | float | None = None,
    keep: Sequence[str] | None = None,
    weight: ColumnLike | None = None,
) -> PolarsDataFrame:
    return select_by_gini(data.lazy(), target, min_gini, max_gini, keep, weight).collect()


@select_by_gini.register
def _select_by_gini_pandas(
    data: PandasDataFrame,
    target: ColumnLike,
    min_gini: int | float = 0.05,
    max_gini: int | float | None = None,
    keep: Sequence[str] | None = None,
    weight: ColumnLike | None = None,
) -> PandasDataFrame:
    kept = select_by_gini(pl.from_pandas(data).lazy(), target, min_gini, max_gini, keep,
                        weight).collect_schema().names()
    return data[kept]
