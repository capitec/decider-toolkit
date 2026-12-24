import math

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.types.data_frame import PandasSeries, PolarsSeries


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def roc_auc(
    target: PolarsSeries,
    prediction: PolarsSeries,
    weight: PolarsSeries | None = None,
) -> float:
    """
    Measure how well predictions separate the two outcome classes.

    Computes the Area Under the ROC Curve (AUC): the probability that a randomly
    chosen bad (``target = 1``) receives a higher prediction than a randomly chosen
    good (``target = 0``). An AUC of 0.5 means the predictions are no better than
    chance, while 1.0 means they rank every bad above every good.

    Parameters
    ----------
    target : PolarsSeries | PandasSeries
        The 0/1 target per row, where 1 = event (bad/default) and 0 = non-event
        (good/non-default).
    prediction : PolarsSeries | PandasSeries
        The model output per row: a PD, log-odds or negated score. Higher must mean
        riskier, so negate a credit score first.
    weight : PolarsSeries | PandasSeries | None, default=None
        Row weight. A row of weight 2 counts as two rows.

    Returns
    -------
    float
        The AUC, between 0 and 1. NaN when the target has no bads or no goods.

    Notes
    -----
    Rows with a missing target, prediction or weight are dropped first, and so are
    rows whose target is not 0 or 1, such as an indeterminate coded 2. Every distinct
    prediction is a threshold; tied predictions get half credit, through the
    trapezoidal rule over the ROC curve closed with a ``(0, 0)`` point.

    Changed from Credit Crate: ``actual`` / ``predicted`` are renamed ``target`` /
    ``prediction``. It runs as a Polars LazyFrame query instead of the Rust plugin, so
    it takes Series only (no ``pl.Expr``); missing values are dropped instead of
    raising, and ``weight`` is new.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "target":     [0, 0, 1, 1, 1],
    ...     "prediction": [0.1, 0.4, 0.35, 0.8, 0.7],
    ... })
    >>> roc_auc(df["target"], df["prediction"])
    0.8333333333333333
    """
    return _roc_auc(_frame(target, prediction, weight))


@roc_auc.register
def _roc_auc_pandas(
    target: PandasSeries,
    prediction: PandasSeries,
    weight: PandasSeries | None = None,
) -> float:
    return roc_auc(
        series_from_pandas(target, "target"),
        series_from_pandas(prediction, "prediction"),
        None if weight is None else series_from_pandas(weight, "weight"),
    )


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _frame(target: PolarsSeries, prediction: PolarsSeries, weight: PolarsSeries | None) -> pl.LazyFrame:
    """The rows a rank metric uses: target (0 or 1), prediction and weight, none of them missing."""
    if len(target) != len(prediction) or (weight is not None and len(weight) != len(target)):
        raise ValueError(f"target, prediction and weight must be the same length; got {len(target)}, "
                         f"{len(prediction)}" + ("" if weight is None else f" and {len(weight)}"))
    columns = {"target": target, "prediction": prediction.cast(pl.Float64),
               "weight": pl.Series([1.0] * len(target)) if weight is None else weight.cast(pl.Float64)}
    known = (pl.col("target") == 0) | (pl.col("target") == 1)
    return pl.LazyFrame(columns).fill_nan(None).drop_nulls().filter(known)


def _roc_auc(data: pl.LazyFrame) -> float:
    """AUC of a frame of `target`, `prediction` and `weight`, by the trapezoidal rule over every threshold."""
    tpr = pl.col("tp") / pl.col("pos").sum()
    fpr = (pl.col("predicted_positive") - pl.col("tp")) / (pl.col("cnt").sum() - pl.col("pos").sum())
    # Sorted by ascending threshold the curve falls; filling the shift with 0 appends
    # the closing (0, 0) point, and negating flips the integral back to positive.
    next_tpr = pl.col("tpr").shift(-1, fill_value=0.0)
    next_fpr = pl.col("fpr").shift(-1, fill_value=0.0)
    auc = -0.5 * ((pl.col("tpr") + next_tpr) * (next_fpr - pl.col("fpr"))).sum()
    curve = (
        data.group_by("prediction")
        .agg(cnt=pl.col("weight").sum(), pos=(pl.col("weight") * pl.col("target")).sum())
        .sort("prediction")
        .with_columns(predicted_positive=pl.col("cnt").cum_sum(reverse=True),
                      tp=pl.col("pos").cum_sum(reverse=True))
    )
    totals = curve.select(n=pl.col("cnt").sum(), pos=pl.col("pos").sum()).collect()
    n, pos = totals["n"].item(), totals["pos"].item()
    if n is None or pos is None or pos <= 0 or pos >= n:
        return math.nan
    return curve.select(tpr=tpr, fpr=fpr).select(auc=auc).collect().item()
