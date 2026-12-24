"""Date arithmetic shared by the analytics functions that pair, window or group dated snapshots."""
import re

import polars as pl


def local_date(date: pl.Expr) -> pl.Expr:
    """The calendar day of `date` in its own time zone; a cast to `pl.Date` gives the UTC day."""
    # `dt.date` refuses an untyped all-null column, which the coalesce makes a Date.
    return pl.coalesce(date, pl.lit(None, dtype=pl.Date)).dt.date()


def in_months(window: str) -> bool:
    """Whether `window` is a Polars duration in calendar months only (`mo`, `q`, `y`), e.g. "3mo", "-1q" or "1y6mo"."""
    return re.fullmatch(r"-?(\d+(mo|q|y))+", window) is not None


def offset_by(date: pl.Expr, window: str) -> pl.Expr:
    """`date` moved by `window`; a month-end stays a month-end for a window in calendar months."""
    moved = date.dt.offset_by(window)
    if not in_months(window):
        return moved
    return pl.when(date == date.dt.month_end()).then(moved.dt.month_end()).otherwise(moved)
