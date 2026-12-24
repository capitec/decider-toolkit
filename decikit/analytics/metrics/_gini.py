from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.metrics._roc_auc import roc_auc
from decikit.types.data_frame import PandasSeries, PolarsSeries


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def gini(
    target: PolarsSeries,
    prediction: PolarsSeries,
    weight: PolarsSeries | None = None,
) -> float:
    """
    Measure how strongly predictions discriminate between the two outcome classes.

    Computes the Gini coefficient, a rescaling of the ROC AUC: ``gini = 2 * AUC - 1``.
    A value of 0 means the predictions are no better than chance at separating bads
    from goods, 1 means perfect separation, and a negative value means the ranking is
    reversed. Gini is the discrimination measure most commonly quoted for credit
    scorecards.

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
        The Gini coefficient, between -1 and 1. NaN when the target has no bads or no
        goods.

    Notes
    -----
    Rows with a missing target, prediction or weight, or a target that is not 0 or 1,
    are dropped first, as in ``roc_auc``. For the Gini per group, such as per month,
    loop over the groups or use ``partition_by``; there is no expression form.

    Changed from Credit Crate: ``actual`` / ``predicted`` are renamed ``target`` /
    ``prediction``. It runs as a Polars LazyFrame query instead of the Rust plugin
    (benchmarked as fast from 1M rows up), so it takes Series only; missing values
    are dropped instead of raising, and ``weight`` is new.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "target":     [0, 0, 1, 1, 1],
    ...     "prediction": [0.1, 0.4, 0.35, 0.8, 0.7],
    ... })
    >>> gini(df["target"], df["prediction"])
    0.6666666666666665

    Per month:

    >>> {month: gini(part["bad"], part["pd"]) for (month,), part in df.partition_by("month", as_dict=True).items()}
    """
    return 2.0 * roc_auc(target, prediction, weight) - 1.0


@gini.register
def _gini_pandas(
    target: PandasSeries,
    prediction: PandasSeries,
    weight: PandasSeries | None = None,
) -> float:
    return gini(
        series_from_pandas(target, "target"),
        series_from_pandas(prediction, "prediction"),
        None if weight is None else series_from_pandas(weight, "weight"),
    )
