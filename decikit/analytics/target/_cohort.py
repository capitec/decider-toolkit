from typing import Literal

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._dates import local_date
from decikit.analytics._pandas import series_from_pandas
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

CohortPeriod = Literal["month", "quarter", "year"]

_TRUNCATE = {"month": "1mo", "quarter": "1q", "year": "1y"}


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def cohort(
    account: Expr,
    observation_date: Expr,
    open_date: Expr | None = None,
    period: CohortPeriod = "month",
) -> Expr:
    """
    Assign each account its origination cohort, as a date.

    The cohort is the start of the period (month, quarter or year) in which the account
    started, so it sorts and joins correctly, and it can be used as a ``group_by`` of
    ``maturity_table``.

    Parameters
    ----------
    account : PolarsExpr | PolarsSeries | PandasSeries
        Account identifier.
    observation_date : PolarsExpr | PolarsSeries | PandasSeries
        Snapshot date of each row.
    open_date : PolarsExpr | PolarsSeries | PandasSeries | None, default=None
        Account open date per row. If not given, the first observed date of each account
        is used.
    period : {"month", "quarter", "year"}, default="month"
        The length of a cohort.

    Returns
    -------
    PolarsExpr | PolarsSeries | PandasSeries
        A Date column named ``"cohort"`` with the first day of the period, e.g.
        ``2024-03-01`` for a month, ``2024-01-01`` for the quarter or year of that date.
        Every row of an account has the same cohort. The return type matches the input
        type; a pandas result keeps the index.

    Changed from Credit Crate: was ``create_cohort``. It returns a Date truncated to the
    period instead of a string built from an 18-option format such as ``"year_quarter"``,
    and takes an optional ``open_date``.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> df = pl.DataFrame({
    ...     "account": [1, 1, 2],
    ...     "date": [date(2024, 3, 15), date(2024, 4, 15), date(2024, 5, 2)],
    ... })
    >>> cohort(df["account"], df["date"], period="quarter").to_list()
    [datetime.date(2024, 1, 1), datetime.date(2024, 1, 1), datetime.date(2024, 4, 1)]
    >>> df.with_columns(cohort(pl.col("account"), pl.col("date")))
    shape: (3, 3)
    ┌─────────┬────────────┬────────────┐
    │ account ┆ date       ┆ cohort     │
    │ ---     ┆ ---        ┆ ---        │
    │ i64     ┆ date       ┆ date       │
    ╞═════════╪════════════╪════════════╡
    │ 1       ┆ 2024-03-15 ┆ 2024-03-01 │
    │ 1       ┆ 2024-04-15 ┆ 2024-03-01 │
    │ 2       ┆ 2024-05-02 ┆ 2024-05-01 │
    └─────────┴────────────┴────────────┘
    """
    start = open_date if open_date is not None else observation_date.min().over(account)
    return local_date(start).dt.truncate(_TRUNCATE[period]).alias("cohort")


@cohort.register
def _cohort_polars(
    account: PolarsSeries,
    observation_date: PolarsSeries,
    open_date: PolarsSeries | None = None,
    period: CohortPeriod = "month",
) -> PolarsSeries:
    columns = [account.alias("account"), observation_date.alias("observation_date")]
    if open_date is not None:
        columns.append(open_date.alias("open_date"))
    return (
        pl.LazyFrame(columns)
        .select(cohort(pl.col("account"), pl.col("observation_date"),
                       None if open_date is None else pl.col("open_date"), period))
        .collect()
        .to_series()
    )


@cohort.register
def _cohort_pandas(
    account: PandasSeries,
    observation_date: PandasSeries,
    open_date: PandasSeries | None = None,
    period: CohortPeriod = "month",
) -> PandasSeries:
    result = _cohort_polars(
        series_from_pandas(account, "account"), series_from_pandas(observation_date, "observation_date"),
        None if open_date is None else series_from_pandas(open_date, "open_date"), period,
    ).to_pandas()
    result.index = account.index
    return result
