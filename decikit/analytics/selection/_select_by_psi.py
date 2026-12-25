from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.selection._screen import (
    FrameLike, as_polars, passes, resolve_weight, score_frame, unscored)
from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def select_by_psi(
    baseline: PolarsLazyFrame,
    current: FrameLike,
    max_psi: int | float = 0.25,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    keep: Sequence[str] | None = None,
    baseline_weight: str | None = None,
    current_weight: str | None = None,
) -> PolarsLazyFrame:
    """
    Drop the features whose distribution shifted between two populations.

    Compares each feature of ``baseline``, such as the development sample, with the same
    feature of ``current``, such as a recent or out-of-time sample, by Population
    Stability Index (PSI) and keeps the stable ones. As a rule of thumb, below 0.1 the
    population is stable, 0.1 to 0.25 shows a moderate shift, and above 0.25 a major one.

    Parameters
    ----------
    baseline : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Reference population. Its type is the type of the result.
    current : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Comparison population. It may be of another frame type than ``baseline``.
    max_psi : float, default=0.25
        Highest PSI a feature may have and be kept (inclusive).
    n_bins : int, default=10
        Number of quantile bins derived from the baseline.
    special_values : list[float | str] | None, default=None
        Sentinel codes put in their own bins.
    keep : list[str] | None, default=None
        Columns never dropped and never scored (identifiers, dates).
    baseline_weight : str | None, default=None
        Name of the row weight column in ``baseline``.
    current_weight : str | None, default=None
        Name of the row weight column in ``current``.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        ``baseline`` with the unstable features removed, of the same type, columns in
        their original order. A pandas frame keeps its dtypes and index.

    Notes
    -----
    The scores are the ``psi`` of ``feature_scores``: bins are fitted to the baseline
    feature (weighted by ``baseline_weight``), and missing values have their own bin.
    The weight columns are not scored; ``baseline_weight``, and a ``baseline`` column
    with the name of ``current_weight``, stay in the result, as do the ``keep`` columns.
    A feature missing from ``current``, or whose PSI is null, NaN or infinite, is
    dropped. A column of a type that cannot be binned, such as a date, is passed through
    unscored, as the ``keep`` columns are. A LazyFrame is collected to score the
    features; the result is a LazyFrame selecting the kept columns.

    Changed from Credit Crate: was ``filter_psi``. ``bin_cuts`` is dropped, ``bin_count``
    is ``n_bins``, missing values are a bin of their own instead of being removed,
    categorical features are scored instead of passed through, and the two weights and
    LazyFrame input are new.

    Examples
    --------
    >>> import polars as pl
    >>> baseline = pl.DataFrame({
    ...     "account_id": list(range(8)),
    ...     "income": [1, 2, 3, 4, 5, 6, 7, 8],
    ...     "age": [20, 25, 30, 35, 40, 45, 50, 55],
    ... })
    >>> current = pl.DataFrame({
    ...     "account_id": list(range(8, 16)),
    ...     "income": [1, 2, 3, 4, 5, 6, 7, 8],
    ...     "age": [50, 52, 54, 56, 58, 60, 62, 64],
    ... })
    >>> select_by_psi(baseline, current, max_psi=0.25, n_bins=4, keep=["account_id"]).columns
    ['account_id', 'income']
    """
    frame = baseline.collect()
    current_frame = as_polars(current)
    base_weight, base_weight_names = resolve_weight(frame, baseline_weight)
    cur_weight, cur_weight_names = resolve_weight(current_frame, current_weight)
    protected = {*base_weight_names, *cur_weight_names, *(keep or ())}
    protected |= unscored(frame, [c for c in frame.columns if c not in protected], "psi")
    features = [c for c in frame.columns if c not in protected]
    scores = score_frame(frame, features, None, None, None, current_frame, base_weight, cur_weight,
                         n_bins, special_values, metrics=("psi",))
    passed = {row["feature"] for row in scores.iter_rows(named=True) if passes(row["psi"], None, max_psi)}
    return baseline.select([c for c in frame.columns if c in protected or c in passed])


@select_by_psi.register
def _select_by_psi_frame(
    baseline: PolarsDataFrame,
    current: FrameLike,
    max_psi: int | float = 0.25,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    keep: Sequence[str] | None = None,
    baseline_weight: str | None = None,
    current_weight: str | None = None,
) -> PolarsDataFrame:
    return select_by_psi(baseline.lazy(), current, max_psi, n_bins, special_values, keep, baseline_weight,
                         current_weight).collect()


@select_by_psi.register
def _select_by_psi_pandas(
    baseline: PandasDataFrame,
    current: FrameLike,
    max_psi: int | float = 0.25,
    n_bins: int = 10,
    special_values: Sequence[SpecialCode] | None = None,
    keep: Sequence[str] | None = None,
    baseline_weight: str | None = None,
    current_weight: str | None = None,
) -> PandasDataFrame:
    kept = select_by_psi(pl.from_pandas(baseline).lazy(), current, max_psi, n_bins, special_values, keep,
                         baseline_weight, current_weight).collect_schema().names()
    return baseline[kept]
