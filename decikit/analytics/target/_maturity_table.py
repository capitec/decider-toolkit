from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsSeries


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def maturity_table(
    default_flag: PolarsSeries,
    account: PolarsSeries,
    observation_date: PolarsSeries,
    open_date: PolarsSeries | None = None,
    group_by: Sequence[PolarsSeries] | None = None,
) -> PolarsDataFrame:
    """
    Compute defaults, accounts and the default rate per month on book, optionally per
    segment.

    The table feeds maturity and vintage curves: how many of the accounts that have
    reached month ``k`` on the books were in default at that point.

    Parameters
    ----------
    default_flag : PolarsSeries | PandasSeries
        Default status per row: 1 = in default, 0 = not.
    account : PolarsSeries | PandasSeries
        Account identifier.
    observation_date : PolarsSeries | PandasSeries
        Snapshot date of each row.
    open_date : PolarsSeries | PandasSeries | None, default=None
        Account open date per row. If not given, the first observed date of each account
        is used.
    group_by : list[PolarsSeries] | list[PandasSeries] | None, default=None
        Extra dimensions to report by, e.g. a segment or a ``cohort``. Each Series
        keeps its name as a column of the table.

    Returns
    -------
    PolarsDataFrame | PandasDataFrame
        A DataFrame of the same framework as the inputs with columns ``*group_by``,
        ``on_book``, ``defaults``, ``accounts`` and ``default_rate``, sorted by the
        group columns and then ``on_book``.

    Notes
    -----
    ``on_book`` is the number of calendar months from the open date to the observation
    date, counting the open month as 1:

        on_book = (year * 12 + month of observation) - (year * 12 + month of open) + 1

    Only the last observation of each account in each calendar month is used, and rows
    before the open month are left out. ``defaults`` sums the default flag over those
    rows, ``accounts`` counts the distinct accounts observed at that ``on_book``, and
    ``default_rate = defaults / accounts``. A group of a row is the group of the
    account's last observation in the month.

    Changed from Credit Crate: was ``on_book_default``. Only months on book are
    supported; cc's ``"days"`` unit crashed, so ``on_book_unit`` is dropped. The
    ``accounts`` denominator and ``default_rate`` are added, the result is a plain
    table instead of a struct expression, and the grouping is a ``group_by`` rather
    than window partition keys. The expression (struct) overload is dropped.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> df = pl.DataFrame({
    ...     "account": [1, 1, 1, 2, 2],
    ...     "date": [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31),
    ...              date(2024, 2, 29), date(2024, 3, 31)],
    ...     "default": [0, 0, 1, 0, 0],
    ... })
    >>> maturity_table(df["default"], df["account"], df["date"])
    shape: (3, 4)
    ┌─────────┬──────────┬──────────┬──────────────┐
    │ on_book ┆ defaults ┆ accounts ┆ default_rate │
    │ ---     ┆ ---      ┆ ---      ┆ ---          │
    │ i32     ┆ i64      ┆ i64      ┆ f64          │
    ╞═════════╪══════════╪══════════╪══════════════╡
    │ 1       ┆ 0        ┆ 2        ┆ 0.0          │
    │ 2       ┆ 0        ┆ 2        ┆ 0.0          │
    │ 3       ┆ 1        ┆ 1        ┆ 1.0          │
    └─────────┴──────────┴──────────┴──────────────┘
    """
    groups = list(group_by or [])
    columns = [default_flag.alias("__default_flag"), account.alias("__account"),
               observation_date.alias("__observation_date"), *groups]
    if open_date is not None:
        columns.append(open_date.alias("__open_date"))
    return _table(pl.LazyFrame(columns), [g.name for g in groups], open_date is not None).collect()


@maturity_table.register
def _maturity_table_pandas(
    default_flag: PandasSeries,
    account: PandasSeries,
    observation_date: PandasSeries,
    open_date: PandasSeries | None = None,
    group_by: Sequence[PandasSeries] | None = None,
) -> PandasDataFrame:
    groups = [series_from_pandas(g, f"group_{i}") for i, g in enumerate(group_by or [])]
    return maturity_table(
        series_from_pandas(default_flag, "default_flag"), series_from_pandas(account, "account"),
        series_from_pandas(observation_date, "observation_date"),
        None if open_date is None else series_from_pandas(open_date, "open_date"),
        groups,
    ).to_pandas()


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _month_index(date: pl.Expr) -> pl.Expr:
    return date.dt.year().cast(pl.Int32) * 12 + date.dt.month().cast(pl.Int32)


def _table(data: pl.LazyFrame, groups: list[str], has_open_date: bool) -> pl.LazyFrame:
    """The maturity table of a frame with the internal `__` columns and the group columns."""
    observed = _month_index(pl.col("__observation_date"))
    started = _month_index(pl.col("__open_date")) if has_open_date else observed.min().over("__account")
    return (
        data.with_columns(__month=observed, __on_book=observed - started + 1)
        .sort("__observation_date", maintain_order=True)
        # The last row of an account in a month stands for the month.
        .group_by("__account", "__month", maintain_order=True)
        .last()
        .filter(pl.col("__on_book") >= 1)
        .group_by(*groups, pl.col("__on_book").alias("on_book"))
        .agg(
            defaults=pl.col("__default_flag").sum().cast(pl.Int64),
            accounts=pl.col("__account").n_unique().cast(pl.Int64),
        )
        .with_columns(default_rate=pl.col("defaults") / pl.col("accounts"))
        .sort(*groups, "on_book")
    )
