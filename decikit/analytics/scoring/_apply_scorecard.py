from collections.abc import Mapping

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.binning import apply_bins
from decikit.analytics.binning._apply_bins import _numeric
from decikit.types.bins import NanHandling, ScoredBins
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def apply_scorecard(
    data: PolarsLazyFrame,
    /,
    scorecard: Mapping[str, ScoredBins],
    only_total: bool = False,
    nan_handling: NanHandling = "missing",
) -> PolarsLazyFrame:
    """
    Score a sample with a scorecard, keeping all input columns.

    Each scored variable's value is matched to its bin, as ``apply_bins`` matches it,
    and gets that bin's points; the points are then summed into the score. The same
    scorecard bound as a pipeline step (``points.bind(scorecard=...)``) gives the same
    points, which an equivalence test checks.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The sample to score, with a column per variable of the scorecard.
    scorecard : dict[str, ScoredBins]
        Output of ``scorecard``, or ScoredBins loaded from a file, by variable.
    only_total : bool, default=False
        Add only the total ``score``, not the points per variable.
    nan_handling : {"missing", "error"}, default="missing"
        What a NaN does: score as a null does, or raise a ``ValueError`` naming the column.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The same kind of frame as the input, with every input column, a
        ``{variable}_points`` column per variable (unless ``only_total``), and
        ``score``, the sum of the points.

    Notes
    -----
    A missing value (null or NaN) scores the missing bin's points, and a value in no bin
    (such as an unseen category) the variable's ``default_points``. Without a missing bin, a
    null or NaN scores ``default_points``.

    Changed from Credit Crate: was ``variable_points``, which took hand-typed condition
    strings (``">= 25 and <= 35"``) and parsed integers only. It now takes the
    ``ScoredBins`` that ``scorecard`` returns, keeps the input columns (they were
    dropped), names the points ``{variable}_points`` (was ``_pts``), and
    ``include_score`` is replaced by ``only_total``.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({"age": [22, 30, None], "income": [1000, 5000, 3000]})
    >>> apply_scorecard(df, card)            # age, income, age_points, income_points, score
    >>> apply_scorecard(df, card, only_total=True)   # age, income, score
    """
    points = [_points(name, bins, nan_handling).alias(f"{name}_points") for name, bins in scorecard.items()]
    scored = data.with_columns(points)
    scored = scored.with_columns(score=pl.sum_horizontal(f"{name}_points" for name in scorecard))
    if only_total:
        scored = scored.drop(f"{name}_points" for name in scorecard)
    return scored


@apply_scorecard.register
def _apply_scorecard_polars(
    data: PolarsDataFrame,
    /,
    scorecard: Mapping[str, ScoredBins],
    only_total: bool = False,
    nan_handling: NanHandling = "missing",
) -> PolarsDataFrame:
    return apply_scorecard(data.lazy(), scorecard, only_total, nan_handling).collect()


@apply_scorecard.register
def _apply_scorecard_pandas(
    data: PandasDataFrame,
    /,
    scorecard: Mapping[str, ScoredBins],
    only_total: bool = False,
    nan_handling: NanHandling = "missing",
) -> PandasDataFrame:
    result = apply_scorecard(pl.from_pandas(data).lazy(), scorecard, only_total, nan_handling).collect().to_pandas()
    result.index = data.index
    return result


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _points(name: str, bins: ScoredBins, nan_handling: NanHandling) -> pl.Expr:
    """The points of column `name`: its bin's, the missing bin's for a null or NaN, `default_points` in no bin."""
    feature = pl.col(name)
    index = apply_bins(feature, bins, to="index", nan_handling=nan_handling)
    missing = next((i for i, b in enumerate(bins.bins) if b.special is not None and b.special.code is None), None)
    points = index.replace_strict(list(range(len(bins.bins))), [b.points for b in bins.bins],
                                  return_dtype=pl.Float64)
    if missing is None:
        return points.fill_null(bins.default_points)
    # apply_bins sends a value in no bin to the missing bin too; only a null or NaN scores the missing points.
    absent = feature.is_null()
    if _numeric(bins):
        absent = absent | feature.cast(pl.Float64, strict=False).is_nan()
    unmatched = (index == missing) & ~absent
    return pl.when(unmatched).then(pl.lit(bins.default_points)).otherwise(points)
