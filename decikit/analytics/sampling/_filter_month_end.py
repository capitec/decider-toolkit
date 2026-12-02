import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

_ROW = "__decikit_row"


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def filter_month_end(
    data: PolarsLazyFrame,
    observation_date: str,
    account: str,
) -> PolarsLazyFrame:
    """
    Keep the latest record of each account in each calendar month.

    Reduces a daily or intra-month history to a month-end snapshot with exactly one row
    per account and month. "Month end" is the latest date present in the data for that
    account and month, which need not be the last day of the month.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Frame with several dated records per account.
    observation_date : str
        Name of the snapshot date column in ``data``.
    account : str
        Name of the account identifier column in ``data``.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The same kind of frame as ``data``, with all its columns, one row per
        (account, year, month), in the input row order. A pandas result keeps the
        index of the rows it kept.

    Notes
    -----
    Rows with a missing date are dropped. When an account has several rows on its
    latest date of a month, the last of them in input order is kept.

    Changed from Credit Crate: moved from featurisation; was given ``date`` and
    ``partition_by`` as a name or expression. Keeps exactly one row when the latest
    date is tied, where Credit Crate kept every tied row; adds pandas.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> df = pl.DataFrame({
    ...     "account": ["a", "a", "a", "b", "b"],
    ...     "observation_date": [date(2024, 1, 15), date(2024, 1, 31), date(2024, 2, 10), date(2024, 1, 5), date(2024, 1, 5)],
    ...     "balance": [10, 20, 30, 40, 50],
    ... })
    >>> filter_month_end(df, "observation_date", "account")
    shape: (3, 3)
    ┌─────────┬──────────────────┬─────────┐
    │ account ┆ observation_date ┆ balance │
    │ ---     ┆ ---              ┆ ---     │
    │ str     ┆ date             ┆ i64     │
    ╞═════════╪══════════════════╪═════════╡
    │ a       ┆ 2024-01-31       ┆ 20      │
    │ a       ┆ 2024-02-10       ┆ 30      │
    │ b       ┆ 2024-01-05       ┆ 50      │
    └─────────┴──────────────────┴─────────┘
    """
    return data.with_row_index(_ROW).filter(_is_month_end(observation_date, account)).drop(_ROW)


@filter_month_end.register
def _filter_month_end_polars(
    data: PolarsDataFrame,
    observation_date: str,
    account: str,
) -> PolarsDataFrame:
    return filter_month_end(data.lazy(), observation_date, account).collect()


@filter_month_end.register
def _filter_month_end_pandas(
    data: PandasDataFrame,
    observation_date: str,
    account: str,
) -> PandasDataFrame:
    columns = pl.from_pandas(data[[observation_date, account]]).lazy()
    rows = columns.with_row_index(_ROW).filter(_is_month_end(observation_date, account)).collect()[_ROW]
    return data.iloc[rows.to_list()]


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _is_month_end(observation_date: str, account: str) -> pl.Expr:
    """Whether a row is the last one on the latest date of its account and month, given a `_ROW` position column."""
    date = pl.col(observation_date)
    row = pl.col(_ROW)
    last = row.sort_by(date, row).last().over(account, date.dt.year(), date.dt.month())
    return date.is_not_null() & (row == last)
