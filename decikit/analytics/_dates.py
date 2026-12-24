"""Date arithmetic shared by the analytics functions that pair, window or group dated snapshots."""
import re

import polars as pl


def local_date(date: pl.Expr) -> pl.Expr:
    """The calendar day of `date` in its own time zone; a cast to `pl.Date` alone gives the UTC day."""
    return date.map_batches(_local_date, pl.Date, is_elementwise=True)


def _local_date(date: pl.Series) -> pl.Series:
    # Only a zoned column needs its zone dropped; polars refuses to do that on any other type.
    if isinstance(date.dtype, pl.Datetime) and date.dtype.time_zone is not None:
        date = date.dt.replace_time_zone(None)
    return date.cast(pl.Date)


def in_months(window: str) -> bool:
    """Whether `window` is a Polars duration in calendar months only (`mo`, `q`, `y`), e.g. "3mo", "-1q" or "1y6mo"."""
    return re.fullmatch(r"-?(\d+(mo|q|y))+", window) is not None


def offset_by(date: pl.Expr, window: str) -> pl.Expr:
    """`date` moved by `window`; a month-end stays a month-end for a window in calendar months."""
    moved = date.dt.offset_by(window)
    if not in_months(window):
        return moved
    return pl.when(date == date.dt.month_end()).then(moved.dt.month_end()).otherwise(moved)
