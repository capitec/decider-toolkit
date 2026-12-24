import re
from typing import Literal

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

TargetDefinition = Literal["ever", "point_in_time"]

COLUMN_NAME: str = "target_default"


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def target_default(
    default_flag: Expr,
    account: Expr,
    observation_date: Expr,
    performance_window: str,
    definition: TargetDefinition = "ever",
) -> Expr:
    """
    Label whether an account defaults within a forward performance window.

    For each observation at date ``t`` the function looks ahead ``performance_window``
    and returns the account's future default behaviour, the dependent variable (y) of a
    credit-risk model. Also known as the performance default.

    Parameters
    ----------
    default_flag : PolarsExpr | PolarsSeries | PandasSeries
        Default status per row: 1 = in default, 0 = not.
    account : PolarsExpr | PolarsSeries | PandasSeries
        Account identifier. The window looks ahead within each account.
    observation_date : PolarsExpr | PolarsSeries | PandasSeries
        Snapshot date of each row, which anchors the window. Rows may come in any order.
    performance_window : str
        Length of the forward window as a Polars duration of months or days, e.g.
        ``"12mo"`` or ``"90d"``. Anything else raises a ``ValueError``.
    definition : {"ever", "point_in_time"}, default="ever"
        ``"ever"`` is 1 if the account defaulted at any point in the window
        ``(t, t + N]``. ``"point_in_time"`` is the default status at ``t + N``.

    Returns
    -------
    PolarsExpr | PolarsSeries | PandasSeries
        An Int8 column named ``"target_default"`` of the same framework as the inputs
        (``Int8`` with NA for pandas): 1 = default, 0 = no default, null where the
        label is unknown (see Notes). A pandas result keeps the index.

    Notes
    -----
    A row is null when the window is not fully observed, that is when ``t + N`` is after
    the account's last observation date, when the account is already in default at
    ``t``, or when no row falls in the window (``"ever"``) or on ``t + N``
    (``"point_in_time"``).

    With a window in months, each calendar month collapses to one record: the last
    observed row of the month, which is the last in input order when several rows share
    the month's latest date. All rows of a month get the same label, the window runs
    over whole months, so ``"2mo"`` from any day of January covers February and March, and
    ``"point_in_time"`` reads the month-end status of March. The account is in default
    at ``t`` when its month-end status of the month of ``t`` is 1. The censoring check
    compares months. With a window in days the dates are exact.

    The Expr works inside ``with_columns`` and ``select`` of a DataFrame or LazyFrame,
    in any row order, because the window runs per account ordered by date.

    Changed from Credit Crate: was ``strategy``, renamed ``definition``, and was ``default``
    and ``account_key``. A window that runs past the account's last observation is null
    instead of 0 (or the partial maximum), an account already in default at ``t`` is
    null, the docstring now states the window as ``(t, t + N]`` (it said
    ``[t, t + N)``), and pandas returns ``Int8`` instead of object.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> df = pl.DataFrame({
    ...     "account": [1, 1, 1, 1],
    ...     "date": [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31), date(2024, 4, 30)],
    ...     "default": [0, 0, 1, 1],
    ... })
    >>> df.with_columns(
    ...     target_default(pl.col("default"), pl.col("account"), pl.col("date"), "2mo")
    ... )
    shape: (4, 4)
    ┌─────────┬────────────┬─────────┬────────────────┐
    │ account ┆ date       ┆ default ┆ target_default │
    │ ---     ┆ ---        ┆ ---     ┆ ---            │
    │ i64     ┆ date       ┆ i64     ┆ i8             │
    ╞═════════╪════════════╪═════════╪════════════════╡
    │ 1       ┆ 2024-01-31 ┆ 0       ┆ 1              │
    │ 1       ┆ 2024-02-29 ┆ 0       ┆ 1              │
    │ 1       ┆ 2024-03-31 ┆ 1       ┆ null           │
    │ 1       ┆ 2024-04-30 ┆ 1       ┆ null           │
    └─────────┴────────────┴─────────┴────────────────┘

    Using pandas:

    >>> import pandas as pd
    >>> pdf = df.to_pandas()
    >>> target_default(pdf["default"], pdf["account"], pdf["date"], "2mo").tolist()
    [1, 1, <NA>, <NA>]
    """
    count, unit = _parse_window(performance_window)
    monthly = unit == "mo"

    if monthly:
        index = observation_date.cast(pl.Date).dt.month_start()
        # Only the last record of a month speaks for the month.
        value = current = (
            default_flag.filter(observation_date == observation_date.max()).last().over(account, index)
        )
    else:
        index = observation_date
        value = default_flag
        current = default_flag

    if definition == "ever":
        window = value.max().rolling(index, period=performance_window, offset=f"0{unit}")
    else:
        window = value.max().rolling(index, period=f"1{unit}", offset=f"{count - 1}{unit}")
    label = window.over(account, order_by=observation_date)

    censored = index.dt.offset_by(performance_window) > index.max().over(account)
    return (
        pl.when(censored.not_() & (current != 1))
        .then(label)
        .cast(pl.Int8)
        .alias(COLUMN_NAME)
    )


@target_default.register
def _target_default_polars(
    default_flag: PolarsSeries,
    account: PolarsSeries,
    observation_date: PolarsSeries,
    performance_window: str,
    definition: TargetDefinition = "ever",
) -> PolarsSeries:
    return (
        pl.LazyFrame([default_flag.alias("default_flag"), account.alias("account"),
                      observation_date.alias("observation_date")])
        .select(target_default(pl.col("default_flag"), pl.col("account"), pl.col("observation_date"),
                               performance_window, definition))
        .collect()
        .to_series()
    )


@target_default.register
def _target_default_pandas(
    default_flag: PandasSeries,
    account: PandasSeries,
    observation_date: PandasSeries,
    performance_window: str,
    definition: TargetDefinition = "ever",
) -> PandasSeries:
    result = _target_default_polars(
        series_from_pandas(default_flag, "default_flag"),
        series_from_pandas(account, "account"),
        series_from_pandas(observation_date, "observation_date"),
        performance_window,
        definition,
    )
    series = result.to_pandas().astype("Int8")
    series.index = default_flag.index
    return series


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _parse_window(performance_window: str) -> tuple[int, str]:
    """The count and unit (`"mo"` or `"d"`) of a window such as `"3mo"`."""
    match = re.fullmatch(r"(\d+)(mo|d)", performance_window)
    if match is None or int(match.group(1)) < 1:
        raise ValueError(
            f"Invalid `performance_window` value {performance_window!r}. Expected a positive "
            "number of months or days ending in 'mo' or 'd', e.g. '3mo' or '10d'."
        )
    return int(match.group(1)), match.group(2)
