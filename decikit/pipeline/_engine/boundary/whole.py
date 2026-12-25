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


def int64_series(series: pl.Series, subject: str) -> pl.Series:
    """A numeric column as Int64, refusing what `int64_array` refuses; `subject` names it in an overflow's message.

    Examples
    --------
    ```python
    int64_series(pl.Series("n", [7.0, None]), "item field 'n'")   # [7, None]
    int64_series(pl.Series("n", [1e19]), "item field 'n'")        # OverflowError
    ```
    """
    if series.dtype.is_float() or series.dtype == pl.Decimal:
        check_series(series)
    try:
        return series.cast(pl.Int64, strict=True)
    except pl.exceptions.InvalidOperationError as e:
        raise OverflowError(f"{subject} is declared int but holds a value beyond int64: {e}") from None
