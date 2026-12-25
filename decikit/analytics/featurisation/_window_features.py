from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._dates import in_months, offset_by
from decikit.analytics.featurisation._ratio import Ratio
from decikit.analytics.featurisation._window_feature import WindowFeature
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

ALL_HISTORY = "36500d"
"""Look-back used for a feature without a window: a hundred years reaches every observation."""

_ROW = "__decikit_row"

_OPERATIONS = {
    "sum": pl.Expr.sum,
    "mean": pl.Expr.mean,
    "max": pl.Expr.max,
    "min": pl.Expr.min,
    "first": pl.Expr.first,
    "last": pl.Expr.last,
}

_SUM_DTYPES = {pl.Int32: pl.Int64, pl.UInt32: pl.Int64, pl.Float16: pl.Float64, pl.Float32: pl.Float64}
"""The dtype a column is summed in, where polars would sum it in its own and overflow or round."""


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def window_features(
    data: PolarsLazyFrame,
    features: Sequence[WindowFeature | Ratio],
    observation_date: str,
    account: str | None = None,
) -> PolarsLazyFrame:
    """
    Add one column per window feature, each calculated over a look-back window from the
    observation date, per account.

    Every time-based feature is built by this one function: the frame, the date and the
    account are given once, and each feature is a ``WindowFeature`` (a column, an
    operation and a window) or a ``Ratio`` of two of them. The window of a row looks
    back from its observation date and includes it, ``(t - window, t]``. Build many
    ratios at once with ``ratio_pairs``.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Frame with dated records per account.
    features : list[WindowFeature | Ratio]
        Features to add, written by hand or from ``ratio_pairs``.
    observation_date : str
        Name of the snapshot date column the windows look back from.
    account : str | None, default=None
        Name of the account identifier column. Windows roll per account; if not given,
        across the whole frame.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The same kind of frame as the input, with its columns and row order unchanged
        and one column added per feature: ``{feature}_{operation}_{window}``
        (``{feature}_{operation}_all`` without a window), or
        ``{numerator}__per__{denominator}`` for a ratio. A ``Ratio`` adds only its ratio
        column, not the two features it divides.

    Notes
    -----
    Windows in months (``mo``, ``q`` or ``y``) follow calendar months, and from a month-end date the window starts
    at a month-end: ``"1mo"`` on 30 April is ``(31 March, 30 April]``, so month-end data
    holds one row per month. A value is null unless the account's own
    history covers the whole window, that is ``t - window`` is not before the account's
    first observation date; a feature without a window uses all history up to ``t`` and
    is always covered. Periods are observation rows, which are months on month-end data.
    A ratio is null where its denominator is zero or null. A ``sum`` is calculated in 64 bits:
    it is ``Int64`` over an ``Int32`` or ``UInt32`` column and ``Float64`` over a ``Float32`` one.
    A ``sum`` or ``mean`` of floats that cancel, such as a payment and its reversal, can be a rounding
    error away from zero, and a ratio over it is then very large.

    Only the ``sum``, ``mean``, ``max``, ``min``, ``first`` and ``last`` operations are
    available; the remaining operations of the specification raise ``NotImplementedError``
    on ``WindowFeature``. Pyspark frames are not supported.

    Changed from Credit Crate: was ``ratio_features``. It takes ``WindowFeature`` as well
    as ``Ratio``, and the date and account are arguments rather than fields of each
    ratio. The history check is per account (it used the earliest date of the whole
    frame), a zero denominator gives null (it gave ``inf``) and the input row order is
    kept (the frame came back sorted by date).

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> data = pl.DataFrame({
    ...     "account": ["a"] * 4 + ["b"] * 3,
    ...     "date": [date(2024, m, 1) for m in (1, 2, 3, 4)] + [date(2024, m, 1) for m in (3, 4, 5)],
    ...     "arrears": [0, 30, 60, 0, 0, 0, 30],
    ...     "turnover": [100.0, 200.0, 300.0, 400.0, 50.0, 150.0, 100.0],
    ... })
    >>> window_features(
    ...     data,
    ...     [
    ...         WindowFeature("arrears", "max", "3mo"),        # worst arrears
    ...         Ratio(
    ...             WindowFeature("turnover", "last", "1mo"),  # this month's turnover
    ...             WindowFeature("turnover", "mean", "3mo"),  # against the 3-month average
    ...         ),
    ...     ],
    ...     observation_date="date",
    ...     account="account",
    ... )
    shape: (7, 6)
    ┌─────────┬────────────┬─────────┬──────────┬─────────────────┬─────────────────────────────────┐
    │ account ┆ date       ┆ arrears ┆ turnover ┆ arrears_max_3mo ┆ turnover_last_1mo__per__turnov… │
    │ ---     ┆ ---        ┆ ---     ┆ ---      ┆ ---             ┆ ---                             │
    │ str     ┆ date       ┆ i64     ┆ f64      ┆ i64             ┆ f64                             │
    ╞═════════╪════════════╪═════════╪══════════╪═════════════════╪═════════════════════════════════╡
    │ a       ┆ 2024-01-01 ┆ 0       ┆ 100.0    ┆ null            ┆ null                            │
    │ a       ┆ 2024-02-01 ┆ 30      ┆ 200.0    ┆ null            ┆ null                            │
    │ a       ┆ 2024-03-01 ┆ 60      ┆ 300.0    ┆ null            ┆ null                            │
    │ a       ┆ 2024-04-01 ┆ 0       ┆ 400.0    ┆ 60              ┆ 1.333333                        │
    │ b       ┆ 2024-03-01 ┆ 0       ┆ 50.0     ┆ null            ┆ null                            │
    │ b       ┆ 2024-04-01 ┆ 0       ┆ 150.0    ┆ null            ┆ null                            │
    │ b       ┆ 2024-05-01 ┆ 30      ┆ 100.0    ┆ null            ┆ null                            │
    └─────────┴────────────┴─────────┴──────────┴─────────────────┴─────────────────────────────────┘
    """
    schema = data.collect_schema()
    columns = [_column(feature, schema, observation_date, account) for feature in features]
    keys = [account, observation_date] if account is not None else [observation_date]
    return (
        data.with_row_index(_ROW)
        .sort(keys, maintain_order=True)
        .with_columns(columns)
        .sort(_ROW)
        .drop(_ROW)
    )


@window_features.register
def _window_features_polars(
    data: PolarsDataFrame,
    features: Sequence[WindowFeature | Ratio],
    observation_date: str,
    account: str | None = None,
) -> PolarsDataFrame:
    return window_features(data.lazy(), features, observation_date, account).collect()


@window_features.register
def _window_features_pandas(
    data: PandasDataFrame,
    features: Sequence[WindowFeature | Ratio],
    observation_date: str,
    account: str | None = None,
) -> PandasDataFrame:
    result = window_features(pl.from_pandas(data).lazy(), features, observation_date, account).collect().to_pandas()
    result.index = data.index
    return result


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _column(feature: WindowFeature | Ratio, schema: pl.Schema, observation_date: str, account: str | None) -> pl.Expr:
    """The expression of one output column, for a frame sorted by account and date."""
    if isinstance(feature, Ratio):
        numerator = _operand(feature.numerator, schema, observation_date, account)
        denominator = _operand(feature.denominator, schema, observation_date, account)
        return pl.when(denominator != 0).then(numerator / denominator).alias(feature.name)
    return _window(feature, schema, observation_date, account).alias(feature.name)


def _operand(feature: WindowFeature, schema: pl.Schema, observation_date: str, account: str | None) -> pl.Expr:
    """One side of a ratio, a Decimal as Float64: polars rounds Decimal quotients to scale and raises on a zero."""
    value = _window(feature, schema, observation_date, account)
    return value.cast(pl.Float64) if schema.get(feature.feature) == pl.Decimal else value


def _window(feature: WindowFeature, schema: pl.Schema, observation_date: str, account: str | None) -> pl.Expr:
    """The operation over `(t - window, t]`, null where the account's history does not cover the window."""
    date = pl.col(observation_date)
    values = pl.col(feature.feature)
    sum_dtype = _SUM_DTYPES.get(schema.get(feature.feature))
    if feature.operation == "sum" and sum_dtype is not None:
        values = values.cast(sum_dtype)
    dtype = schema.get(feature.feature, pl.Null())
    operation = _OPERATIONS[feature.operation](values)
    if (feature.operation == "sum" and dtype.is_float()) or (feature.operation == "mean" and dtype.is_numeric()):
        # Polars rolls these by adding and subtracting floats, so values that left a window of zeros leave a residue.
        operation = pl.when((values != 0).sum() == 0, operation.is_not_null()).then(0.0).otherwise(operation)
    value = operation.rolling(date, period=feature.window or ALL_HISTORY)
    if feature.window is not None and in_months(feature.window):
        # From a month-end, roll from the next day so the window starts at a month-end too.
        shifted = operation.rolling(date.dt.offset_by("1d"), period=feature.window)
        value = pl.when(date == date.dt.month_end()).then(shifted).otherwise(value)
    if account is None:
        first = date.min()
    else:
        value = value.over(account)
        first = date.min().over(account)
    if feature.window is None:
        return value
    return pl.when(offset_by(date, f"-{feature.window}") >= first).then(value)
