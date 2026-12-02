import re
from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics._pandas import series_from_pandas
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsSeries


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def transition_matrix(
    arrears: PolarsSeries,
    account: PolarsSeries,
    observation_date: PolarsSeries,
    bands: Sequence[int | float],
    performance_window: str,
    group_by: Sequence[PolarsSeries] | None = None,
) -> PolarsDataFrame:
    """
    Count how many accounts move between arrears bands over a performance window.

    Every observation at date ``t`` is paired with the same account's observation at
    ``t + performance_window``, and the pair is counted by the arrears band of each. The
    counts are the input of ``roll_rate_table``.

    Parameters
    ----------
    arrears : PolarsSeries | PandasSeries
        Arrears per row. Its unit (days past due or an amount) is the unit of ``bands``.
    account : PolarsSeries | PandasSeries
        Account identifier.
    observation_date : PolarsSeries | PandasSeries
        Snapshot date of each row, assumed to be month-end data (see Notes).
    bands : list[int | float]
        Ascending band edges, e.g. ``[0, 30, 60, 90]``. The input is not changed.
    performance_window : str
        Time between the from and to snapshot as a Polars duration, e.g. ``"6mo"`` or
        ``"30d"``.
    group_by : list[PolarsSeries] | list[PandasSeries] | None, default=None
        Extra dimensions to count by, e.g. a product. Taken from the from row.

    Returns
    -------
    PolarsDataFrame | PandasDataFrame
        A DataFrame of the same framework as the inputs with ``*group_by`` columns, then
        ``from_band`` (an Enum of the band labels, in band order) and one Int64 count
        column per to-band in band order. Every from-band is present, and every cell
        that has no accounts is 0 (with ``group_by``, per group).

    Notes
    -----
    Bands are right-closed. Edges ``[0, 30, 60, 90]`` give ``(-inf, 0]``, ``(0, 30]``,
    ``(30, 60]``, ``(60, 90]`` and ``(90, inf)``, labelled ``"0"``, ``"1-30"``,
    ``"31-60"``, ``"61-90"`` and ``"91+"`` for integer arrears. If the first edge is above
    0, an edge at 0 is added so that ``"0"`` still means no arrears. Non-integer edges
    label a band ``"(a, b]"``.

    A row is paired when the same account has a row on exactly ``t + performance_window``.
    For a window in months, a month-end date maps to the month-end of the target month
    (31 Jan + ``"1mo"`` is 29 Feb, and 29 Feb + ``"1mo"`` is 31 Mar), so month-end data lines
    up. Rows with no partner, or with a missing arrears on either side, are dropped.
    Every row is a from-snapshot, so an account is counted once for each of its dates.

    Changed from Credit Crate: was ``roll_rate``. The window is calendar based
    (``performance_window``) instead of ``from_on_book`` and ``to_on_book`` after the
    open date, so every row pairs with its later self and the book is counted, not one
    pair per account. ``bands`` is no longer changed (cc inserted 0 into it), the top
    label is ``"120+"`` for an edge at 119 (cc gave ``"119+"``), and the ``as_transition_matrix``
    flag is dropped: the result is always the counts. ``group_by`` is added.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> df = pl.DataFrame({
    ...     "account": [1, 1, 1, 2, 2, 2],
    ...     "date": [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31)] * 2,
    ...     "arrears": [0, 20, 40, 0, 0, 100],
    ... })
    >>> transition_matrix(df["arrears"], df["account"], df["date"],
    ...                   bands=[0, 30, 60], performance_window="1mo")
    shape: (4, 5)
    ┌───────────┬─────┬──────┬───────┬─────┐
    │ from_band ┆ 0   ┆ 1-30 ┆ 31-60 ┆ 61+ │
    │ ---       ┆ --- ┆ ---  ┆ ---   ┆ --- │
    │ enum      ┆ i64 ┆ i64  ┆ i64   ┆ i64 │
    ╞═══════════╪═════╪══════╪═══════╪═════╡
    │ 0         ┆ 1   ┆ 1    ┆ 0     ┆ 1   │
    │ 1-30      ┆ 0   ┆ 0    ┆ 1     ┆ 0   │
    │ 31-60     ┆ 0   ┆ 0    ┆ 0     ┆ 0   │
    │ 61+       ┆ 0   ┆ 0    ┆ 0     ┆ 0   │
    └───────────┴─────┴──────┴───────┴─────┘
    """
    edges = _edges(bands)
    labels = _labels(edges)
    columns = [arrears.alias("__arrears"), account.alias("__account"),
               observation_date.cast(pl.Date).alias("__date"), *(group_by or [])]
    return _matrix(pl.LazyFrame(columns), [g.name for g in group_by or []], edges, labels,
                   performance_window).collect()


@transition_matrix.register
def _transition_matrix_pandas(
    arrears: PandasSeries,
    account: PandasSeries,
    observation_date: PandasSeries,
    bands: Sequence[int | float],
    performance_window: str,
    group_by: Sequence[PandasSeries] | None = None,
) -> PandasDataFrame:
    groups = [series_from_pandas(g, f"group_{i}") for i, g in enumerate(group_by or [])]
    return transition_matrix(
        series_from_pandas(arrears, "arrears"), series_from_pandas(account, "account"),
        series_from_pandas(observation_date, "observation_date"), bands, performance_window, groups,
    ).to_pandas()


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _edges(bands: Sequence[int | float]) -> list[int | float]:
    """The band edges, ascending, with an edge at 0 when the first is above it. A new list."""
    edges = list(bands)
    if not edges or any(a >= b for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("`bands` must be a non-empty list of strictly ascending edges.")
    return [0, *edges] if edges[0] > 0 else edges


def _labels(edges: list[int | float]) -> list[str]:
    """One label per right-closed band: `(-inf, e0]`, `(e0, e1]`, ..., `(e_last, inf)`."""
    whole = all(float(e).is_integer() for e in edges)
    fmt = (lambda e: str(int(e))) if whole else (lambda e: f"{e:g}")
    first = "0" if edges[0] == 0 else f"<={fmt(edges[0])}"
    if whole:
        middle = [f"{int(a) + 1}-{int(b)}" for a, b in zip(edges, edges[1:], strict=False)]
        last = f"{int(edges[-1]) + 1}+"
    else:
        middle = [f"({fmt(a)}, {fmt(b)}]" for a, b in zip(edges, edges[1:], strict=False)]
        last = f">{fmt(edges[-1])}"
    return [first, *middle, last]


def _target_date(window: str) -> pl.Expr:
    """The date `window` after `__date`; a month-end stays a month-end for windows in months."""
    date = pl.col("__date")
    moved = date.dt.offset_by(window)
    if re.fullmatch(r"\d+mo", window) is None:
        return moved
    return pl.when(date == date.dt.month_end()).then(moved.dt.month_end()).otherwise(moved)


def _matrix(data: pl.LazyFrame, groups: list[str], edges: list[int | float], labels: list[str],
            window: str) -> pl.LazyFrame:
    band = pl.Enum(labels)
    paired = (
        data.with_columns(__target_date=_target_date(window))
        .join(
            data.select("__account", pl.col("__date").alias("__target_date"), pl.col("__arrears").alias("__to_arrears")),
            on=["__account", "__target_date"], how="inner",
        )
        .filter(pl.col("__arrears").is_not_null() & pl.col("__to_arrears").is_not_null())
        .select(
            *groups,
            pl.col("__arrears").cut(edges, labels=labels, left_closed=False).cast(pl.String).cast(band).alias("from_band"),
            pl.col("__to_arrears").cut(edges, labels=labels, left_closed=False).cast(pl.String).alias("__to_band"),
        )
    )
    counts = paired.group_by(*groups, "from_band").agg(
        *[(pl.col("__to_band") == label).sum().cast(pl.Int64).alias(label) for label in labels]
    )
    every_from = pl.LazyFrame({"from_band": pl.Series(labels, dtype=band)})
    grid = (every_from.join(paired.select(*groups).unique(), how="cross") if groups else every_from)
    return (
        grid.join(counts, on=[*groups, "from_band"], how="left", nulls_equal=True)
        .with_columns(pl.col(labels).fill_null(0))
        .select(*groups, "from_band", *labels)
        .sort(*groups, "from_band")
    )
