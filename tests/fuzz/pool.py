"""The typed steps random pipelines are built from, and the awkward values they are run on.

Every body gives the same answer in Python and in a kernel (no int64 overflow, no domain errors), so any difference a
run shows is the engine's. Bodies stay a line long: they are here to carry values about, not to be interesting.
"""
from datetime import date, timedelta

import polars as pl

from decikit.pipeline import allow_fallback, frame_step, missing_as, param
from decikit.types import Currency, Text


def halve(a: float) -> float:
    return a * 0.5

def add(a: float | None, b: float = missing_as(-2.0)) -> float | None:
    return None if a is None else a + b

def blend(a: float = missing_as(1.0), n: int = missing_as(3)) -> float:
    return a if a > n else n * 0.25

def shorten(n: int) -> int:
    return n // 2

def step_up(n: int | None, by: int = param(1)) -> int | None:
    return None if n is None or n > 1000 else n + by

def bucket(a: float = missing_as(0.5)) -> int:
    return 2 if a > 5 else 1 if a > 0 else 0

def above(a: float = missing_as(0.0), limit: float = param(1.0)) -> bool:
    return a > limit

def odd(n: int | None) -> bool | None:
    return None if n is None else n % 2 == 1

def flip(f: bool = missing_as(False)) -> bool:
    return not f

def pick(f: bool | None, a: float = missing_as(9.0)) -> float:
    return 0.25 if f is None else a if f else 4.0

def charge(m: Currency, rate: float = param(0.0175)) -> Currency:
    return m * rate

def add_fee(m: Currency | None, k: Currency = missing_as(Currency("1.5"))) -> Currency | None:
    return None if m is None else min(m + k, Currency(5000))

def dear(m: Currency = missing_as(Currency(3))) -> bool:
    return m > Currency(2, 5000)

def is_code(s: Text = missing_as("abc")) -> bool:
    return s == "0071" or s.startswith("a")

def tier(n: int = missing_as(0)) -> int:
    return n % 3

def tier_or_none(n: int | None) -> int | None:
    return None if n is None else n % 2

def zero() -> float:
    return 0.0

def one() -> int:
    return 1

@allow_fallback
def tag(s: str | None) -> str:
    return "none" if s is None else s[:3] + "x"

@allow_fallback
def next_day(d: date | None) -> date | None:
    return None if d is None else d + timedelta(days=1)

@allow_fallback
def in_python(a: float | None) -> float | None:
    return None if a is None else float(repr(a))

@frame_step(reads={"a": float}, writes={"out": float})
def doubled(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(out=pl.col("a") * 2)

@frame_step(reads={"n": int}, writes={"out": int | None})
def third(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(out=(pl.col("n") % 3).cast(pl.Int8))

@frame_step(reads={"n": int}, writes={"out": bool | None})
def is_odd(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(out=(pl.col("n") % 2).cast(pl.UInt32))

@frame_step(reads={"a": list[dict]}, writes={"out": int | None})
def first_k(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(out=pl.Series([a[0]["k"] if a else None for a in df["a"].to_list()], dtype=pl.Int64))


STEPS = [halve, add, blend, shorten, step_up, bucket, above, odd, flip, pick, charge, add_fee, dear, is_code, zero, one,
         tag, next_day, in_python]
IN_PYTHON = [tag, next_day, in_python]
CONDITIONS = [above, odd, flip, dear, is_code]
TIERS = [tier, tier_or_none]
FRAME_STEPS = {     # the step, and what it does to one row
    doubled: lambda a: None if a is None else a * 2,
    third: lambda n: None if n is None else n % 3,
    is_odd: lambda n: None if n is None else n % 2 == 1,
    first_k: lambda a: a[0]["k"] if a else None,
}

VALUES = {
    float: [0.0, 1.0, 2.5, -7.25, 6.0, 1e300, float("nan"), float("inf"), float("-inf")],
    int: [0, 1, 2, 3, -5, 1001, 2**53 + 1, 2**63 - 1, 1 - 2**63],
    bool: [True, False],
    str: ["", "abc", "0071", "é" * 20],
    Currency: [Currency(v) for v in ("0", "0.0001", "-3.33", "12.5", "250", "99999999.9999")],
    date: [date(1970, 1, 1), date(2024, 2, 29), date(1899, 12, 31)],
}

# The type of each name, in a row and in an item of its lists. An item's own `x` need not be the row's.
ROW = {"x": float, "y": float, "z": float, "n": int, "k": int, "f": bool, "g": bool, "m": Currency, "c": Currency,
       "s": str, "d": date, "items": list, "scored": list}
ITEM = {"x": int, "y": float, "n": float, "k": int, "f": str, "g": bool, "s": str}

DTYPES = {float: pl.Float64, int: pl.Int64, bool: pl.Boolean, str: pl.String, Currency: pl.Decimal(38, 4),
          date: pl.Date}
DTYPES[list] = pl.List(pl.Struct({name: DTYPES[t] for name, t in ITEM.items()}))
