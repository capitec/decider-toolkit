"""Where a Python value meets a declared number: text never crosses, and a float meets an `int` only when whole."""
from __future__ import annotations

import decimal
from numbers import Real
from typing import Callable, Collection

import numpy as np
import polars as pl

from decikit.exceptions import NotIntegralError
from decikit.pipeline._engine.boundary.errors import ArrowKindError
from decikit.types.decimal import Decimal

_NUMBERS = (Real, np.bool_, Decimal, decimal.Decimal)
# An ABC's isinstance costs a few hundred nanoseconds; the plain types answer first, in one C-level pass.
_PLAIN = frozenset((float, int, bool, type(None)))


def refuse(subject: str, value: object) -> NotIntegralError:
    return NotIntegralError(f"{subject} is declared int but got {value!r}: a float must be a whole number "
                            "(7.0), and is never truncated; round it in a step, or declare the value float")


def refuse_text(values: Collection, dtype: np.dtype, subject: Callable[[int], str]) -> None:
    """Refuse a value that is not a number before numpy casts it to `dtype`, which reads `"False"` as True.

    Examples
    --------
    ```python
    refuse_text([True, "False"], np.dtype(bool), lambda i: "input 'vip'")   # ArrowKindError
    ```
    """
    if _PLAIN.issuperset(map(type, values)):
        return
    for i, x in enumerate(values):
        if x is not None and not isinstance(x, _NUMBERS):
            raise ArrowKindError(f"{subject(i)} is declared {dtype.name} but got {type(x).__name__} {x!r}")


def int64_array(values: list, subject: Callable[[int], str]) -> np.ndarray:
    """`values` as int64, refusing a float that is not a whole number; `subject(i)` names value `i` in the message.

    Examples
    --------
    ```python
    int64_array([7, 8.0], lambda i: "input 'n'")      # array([7, 8])
    int64_array([7.5], lambda i: "input 'n'")         # NotIntegralError
    ```
    """
    try:
        out = np.array(values, np.int64)
    except (ValueError, OverflowError):
        # NaN and infinity stop numpy itself; a plain overflow is not ours to rename.
        for i, x in enumerate(values):
            if isinstance(x, float) and not x.is_integer() or isinstance(x, decimal.Decimal) and not x.is_finite():
                raise refuse(subject(i), x) from None
        raise
    if out.tolist() != values:
        for i, x in enumerate(values):
            if isinstance(x, (float, np.floating, decimal.Decimal, Decimal)) and x != out.item(i):
                raise refuse(subject(i), x)
    return out


def row_input(values: np.ndarray, valid: np.ndarray | None, dtype: np.dtype, name: str, path: str) -> np.ndarray:
    """`values` as the `dtype` that row node `path` (a tree, a table) reads its input `name` in; object is text.

    A compiled row node finds each input by its declared type, so a step's value of another type is
    converted first. As for an input column, a number read as a bool is whether it is not 0 and a float
    read as an int must be whole and fit an int64; text is no number, and a number no text.

    Examples
    --------
    ```python
    row_input(np.array([0, 2]), None, np.dtype(bool), "flag", "p/risk")      # array([False, True])
    row_input(np.array([2.5]), None, np.dtype(np.int64), "n", "p/risk")      # NotIntegralError
    ```
    """
    if dtype == object:
        odd = next((x for x in values.tolist() if x is not None and not isinstance(x, str)), None)
        if odd is not None or values.dtype != object:
            got = values.dtype.name if odd is None else f"{type(odd).__name__} {odd!r:.80}"
            raise ArrowKindError(f"'{name}' is a string input of step '{path}', but got {got}; cast it to a string, "
                                 "or declare the type the data has")
        return values
    subject = lambda _: f"input '{name}' of step '{path}'"
    if valid is not None:
        if not np.count_nonzero(valid):   # a third of the cost of any() on a record
            return np.zeros(len(values), dtype)
        values = np.where(valid, values, 0)
    if values.dtype == object:
        refuse_text(values, dtype, subject)
    if dtype == np.int64 and not np.can_cast(values.dtype, dtype):
        try:
            return int64_array(values.tolist(), subject)
        except OverflowError:
            big = next(x for x in values.tolist() if not -2**63 <= x < 2**63)
            raise ArrowKindError(f"{subject(0)} is declared int but got {big!r}, which does not fit an int64") from None
    return values.astype(dtype)


def check_series(series: pl.Series) -> None:
    """Refuse a float or Decimal column's NaN, infinity or fractional value, before it is cast to an integer.

    Examples
    --------
    ```python
    check_series(pl.Series("n", [7.0, 7.5]))   # NotIntegralError: input 'n' (row 1) ...
    ```
    """
    whole = series == series.round(0) if series.dtype == pl.Decimal else series.is_finite() & (series == series.floor())
    bad = series.is_not_null() & ~whole
    if bad.any():
        row = bad.arg_true()[0]
        raise refuse(f"input '{series.name}'" + (f" (row {row})" if len(series) > 1 else ""), series[row])
