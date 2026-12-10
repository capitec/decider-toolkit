"""Date arithmetic shared by the analytics functions that pair or window month-end snapshots."""
import re

import polars as pl


def in_months(window: str) -> bool:
    """Whether `window` is a Polars duration in whole calendar months, e.g. "3mo" or "-3mo"."""
    return re.fullmatch(r"-?\d+mo", window) is not None


def offset_by(date: pl.Expr, window: str) -> pl.Expr:
    """`date` moved by `window`; a month-end stays a month-end for a window in calendar months."""
    moved = date.dt.offset_by(window)
    if not in_months(window):
        return moved
    return pl.when(date == date.dt.month_end()).then(moved.dt.month_end()).otherwise(moved)
