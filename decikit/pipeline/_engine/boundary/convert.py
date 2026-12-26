"""How a value of each declared type is accepted and stored; every way into a run goes through here.

| declared            | stored as     | takes                                          | refuses |
| float               | float64       | any number or bool                             | anything else |
| int                 | int64         | a whole number that fits int64, bool           | 7.5, NaN, 2**63, anything else |
| bool                | bool          | any number or bool                             | anything else |
| Decimal, Currency   | int64 at scale| Decimal, int, float, text, by the constructor  | bool, NaN, beyond int64, anything else |
| str, Text, bytes    | object        | str (and bytes for Text and bytes)             | anything else |
| date, datetime, time, timedelta | object | itself; a date is its midnight and back     | anything else |
| anything else       | object        | the value as it is                             | nothing |
"""
from __future__ import annotations

import datetime as dt
import decimal
import typing
from functools import lru_cache
from numbers import Real
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
import polars as pl

from decikit.exceptions import NotIntegralError
from decikit.pipeline._engine.boundary.errors import ArrowKindError, OutOfRangeError
from decikit.pipeline._engine.ir.absent import has_optional_key, without_absent
from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.types import decimal_scale, to_raw_input, type_name
from decikit.types.decimal import Decimal

_NUMBERS = (Real, np.bool_, Decimal, decimal.Decimal)
# An ABC's isinstance costs a few hundred nanoseconds; the plain types answer first, in one C-level pass.
_PLAIN = frozenset((float, int, bool, type(None)))
_NONE = type(None)
_POLARS = {"f": pl.Float64, "i": pl.Int64, "b": pl.Boolean}
_TAKES = {str: (str,), bytes: (str, bytes), dt.date: (dt.date,), dt.datetime: (dt.datetime,), dt.time: (dt.time,),
          dt.timedelta: (dt.timedelta,)}
_TEXT = (pl.String, pl.Categorical, pl.Enum)
# The columns read as they are where a type of `_TAKES` is declared.
_COLUMNS = {str: _TEXT, bytes: (*_TEXT, pl.Binary), dt.date: (pl.Date,), dt.datetime: (pl.Datetime,), dt.time: (pl.Time,),
            dt.timedelta: (pl.Duration,)}
_BIG_INTEGERS = (pl.UInt64, pl.Int128, pl.UInt128)
# By dtype kind, the types an array of it takes as they are, one value at a time; one too large for it raises there.
PLAIN = {"f": frozenset((float, int, bool, np.float64, np.int64)), "i": frozenset((int, bool, np.int64)),
         "b": frozenset((bool, np.bool_, int, float))}
# Names value `i` of a sequence in an error.
Subject = Callable[[int], str]


class Rule(NamedTuple):
    """How a value of one declared type is stored: in `dtype`, a Decimal as its int64 at `scale`."""

    label: str
    dtype: np.dtype
    scale: int | None = None
    # For text and times: the Python types taken, and those that pass without a look at the value. A datetime is a
    # date by class, so types are compared, not tested.
    takes: tuple[type, ...] | None = None
    exact: frozenset | None = None
    columns: tuple = ()
    optional: Any = None   # the annotation, when it holds a `NotRequired` key

    @property
    def plain(self) -> bool:
        """Whether `array_of` alone says what is taken, so that nothing is asked of each value first."""
        return self.scale is None and self.takes is None and self.optional is None


_NUMERIC = {t: Rule(t.__name__, np.dtype(t)) for t in (float, int, bool)}
_BY_KIND = {rule.dtype.kind: rule for rule in _NUMERIC.values()}


def rule_for(annotation: Any) -> Rule:
    """The rule of a value declared `annotation`.

    >>> rule_for(int | None).dtype, rule_for(Currency).scale
    (dtype('int64'), 4)
    """
    try:
        return _rule(annotation)
    except TypeError:   # unhashable metadata
        return _rule.__wrapped__(annotation)


@lru_cache(maxsize=1024)
def _rule(annotation: Any) -> Rule:
    if (scale := decimal_scale(annotation)) is not None:
        return Rule(type_name(annotation).removesuffix(" | None"), np.dtype(np.int64), scale)
    t = base_annotation(annotation)
    if isinstance(t, (pl.DataType, pl.datatypes.DataTypeClass)):
        t = Any if t.is_nested() else t.to_python()
    if t in _NUMERIC:
        return _NUMERIC[t]
    if typing.get_origin(t) is typing.Literal:
        t = str if all(isinstance(a, str) for a in typing.get_args(t) if a is not None) else t
    elif isinstance(t, type) and issubclass(t, str):
        t = str
    if t in _TAKES:
        return Rule("str" if t is bytes else t.__name__, np.dtype(object), None, _TAKES[t],
                    frozenset((*_TAKES[t], _NONE)), _COLUMNS[t])
    return Rule(type_name(t), np.dtype(object), optional=annotation if has_optional_key(annotation) else None)


def refuse(subject: str, rule: Rule, value: Any) -> Exception:
    """The error for a `value` that `rule` does not take; every way in words it the same."""
    kind = rule.dtype.kind
    if rule.scale is None and kind in "if" and isinstance(value, _NUMBERS):
        if kind == "f" or _whole(value):
            return beyond(subject, rule, value)
        return NotIntegralError(f"{_said(subject, rule, value)}: a float must be a whole number (7.0), and is never "
                                "truncated; round it in a step, or declare the value float")
    return ArrowKindError(f"{_said(subject, rule, value)}; convert it, or declare the type the data has")


def beyond(subject: str, rule: Rule, value: Any) -> OutOfRangeError:
    """The error for a number too large for what `rule` stores it in."""
    return OutOfRangeError(f"{_said(subject, rule, value)}, which does not fit "
                           f"{'a float64' if rule.dtype.kind == 'f' else 'an int64'}")


def _said(subject: str, rule: Rule, value: Any) -> str:
    name, shown = type(value).__name__, repr(value)
    # A date's repr names its type already.
    got = shown if shown.endswith(")") and f"{name}(" in shown else f"{name} {shown}"
    return f"{subject} is declared {rule.label} but got {got:.100}"


def _whole(x: Any) -> bool:
    try:
        return x == int(x)
    except (ValueError, OverflowError):   # NaN, infinity
        return False


def array_of(values: Sequence, dtype: np.dtype, subject: Subject) -> tuple[np.ndarray, np.ndarray | None]:
    """A list of Python values as `(array, valid)` in `dtype`; the one place a Python number becomes a stored one.

    Examples
    --------
    ```python
    array_of([7, 8.0, None], np.dtype(np.int64), lambda i: "input 'n'")   # (array([7, 8, 0]), array([True, True, False]))
    array_of(["7"], np.dtype(np.int64), lambda i: "input 'n'")            # ArrowKindError
    ```
    """
    kind = dtype.kind
    if kind == "O":
        there = [x is not None for x in values]
        # Element by element, so a list or tuple value stays one element.
        return np.fromiter(values, object, len(values)), np.array(there) if False in there else None
    kinds = set(map(type, values))   # one C-level pass answers both questions for plain values
    valid = None
    if _NONE in kinds:
        valid = np.array([x is not None for x in values], bool)
        values = [0 if x is None else x for x in values]
    rule = _BY_KIND[kind]
    if not kinds <= _PLAIN:
        for i, x in enumerate(values):
            if not isinstance(x, _NUMBERS):
                raise refuse(subject(i), rule, x)
    if kind == "i":
        out = np.array(values)
        if out.dtype == dtype:
            return out, valid
        try:
            out = np.array(values, dtype)
            if out.tolist() == values:
                return out, valid
        except (ValueError, OverflowError):
            pass
        for i, x in enumerate(values):
            if not _whole(x) or not -2**63 <= x < 2**63:
                raise refuse(subject(i), rule, x)
        return np.array(list(map(int, values)), dtype), valid
    try:
        return np.array(values, dtype), valid
    except (ValueError, OverflowError):
        for i, x in enumerate(values):
            try:
                float(x)
            except (ValueError, OverflowError):
                raise refuse(subject(i), rule, x) from None
        raise


def store(values: Sequence, rule: Rule, subject: Subject) -> tuple[np.ndarray, np.ndarray | None]:
    """Values a caller handed in, as `(array, valid)`."""
    if not rule.plain and not (rule.exact and rule.exact.issuperset(map(type, values))):
        values = [stored(x, rule, subject, i) for i, x in enumerate(values)]
    return array_of(values, rule.dtype, subject)


def stored(x: Any, rule: Rule, subject: Subject, i: int) -> Any:
    """One value a caller handed in, as `array_of` takes it: a Decimal as its int64, a text or time checked."""
    if x is None or rule.exact is not None and type(x) in rule.exact:
        return x
    if rule.scale is not None:
        try:
            if not isinstance(x, (bool, np.bool_)):
                return to_raw_input(x, rule.scale)
        except OverflowError:
            raise beyond(subject(i), rule, x) from None
        except (TypeError, ValueError, ArithmeticError):
            pass
        raise refuse(subject(i), rule, x)
    if rule.takes is None:
        return x if rule.optional is None else without_absent(x, rule.optional)
    stamp = isinstance(x, dt.datetime)
    if rule.label == "date" and stamp and x.time() == dt.time():
        return x.date()
    if rule.label == "datetime" and isinstance(x, dt.date) and not stamp:
        return dt.datetime(x.year, x.month, x.day)
    if isinstance(x, rule.takes) and not (rule.label == "date" and stamp):
        return x
    raise refuse(subject(i), rule, x)


def one(x: Any, rule: Rule, subject: Subject) -> Any:
    """One value a step returned, as it is stored."""
    return stored(x, rule, subject, 0) if rule.takes is not None else array_of([x], rule.dtype, subject)[0][0]


def store_override(name: str, value: Any, rule: Rule, n: int) -> tuple[np.ndarray, np.ndarray | None]:
    """One value for every row, or `n` of them, as `(array, valid)`, for a debug session or an experiment."""
    raw = np.empty(n, object)
    try:
        raw[:] = value
    except ValueError:
        raise ValueError(f"can't set {name!r}: give one value or {n} values, not {value!r}") from None
    try:
        return store(raw.tolist(), rule, in_rows(f"'{name}'", n))
    except (ArrowKindError, NotIntegralError) as e:
        raise ValueError(f"can't set {name!r} to {value!r}: {e}") from None


def in_rows(subject: str, n: int) -> Subject:
    """`subject` with the row in it, unless there is only one."""
    return lambda i: f"{subject} (row {i})" if n > 1 else subject


def series_of(s: pl.Series, rule: Rule, subject: Subject) -> pl.Series:
    """A polars column as one of the stored type, by the same rules as `store`; a Decimal's is its int64s."""
    kind, t = rule.dtype.kind, s.dtype
    if kind == "O":
        if rule.takes is None or t == pl.Null or t in rule.columns:
            return s
        return pl.Series(s.name, store(s.to_list(), rule, subject)[0].tolist(), dtype=pl.Object if t == pl.Object else None)
    want = _POLARS[kind]
    if s.null_count() == len(s):
        return pl.Series(s.name, [None] * len(s), dtype=want)
    if rule.scale is not None and (t.is_integer() or t == pl.Decimal):
        # Half-even, as the constructor rounds; what does not fit comes back null.
        cents = s if t == pl.Decimal and t.scale == rule.scale else s.cast(pl.Decimal(38, rule.scale), strict=False)
        cast = cents.to_physical().cast(pl.Int64, strict=False)
        bad = s.is_not_null() & cast.is_null()
    elif rule.scale is None and (t.is_numeric() or t == pl.Boolean):
        if t == want:
            return s
        cast = s.cast(want, strict=False)
        if kind != "i" or t == pl.Boolean or t.is_integer() and t not in _BIG_INTEGERS:
            return cast
        # A float past int64 casts to null, a fraction to a whole number; both show when it is cast back.
        same = s == s.round(0) if t == pl.Decimal else cast.cast(t) == s
        bad = s.is_not_null() & (cast.is_null() | ~same.fill_null(False))
    else:
        # ponytail: anything else is judged value by value, as a record's is; a float column of money is about 3 us a row.
        values, valid = store(s.to_list(), rule, subject)
        out = pl.Series(s.name, values)
        return out if valid is None else out.scatter(np.flatnonzero(~valid), None)
    if bad.any():
        k = bad.arg_true()[0]
        raise (refuse if rule.scale is None else beyond)(subject(k), rule, s[k])
    return cast


def store_series(s: pl.Series, rule: Rule, subject: Subject) -> tuple[np.ndarray, np.ndarray | None]:
    """A polars column as `(array, valid)`."""
    return from_series(series_of(s, rule, subject), rule.optional)


def from_series(s: pl.Series, optional: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
    """A polars Series as `(values, valid)`; nulls hold a zero (or `None` for objects) and are masked.

    A key `optional`, an annotation, declares `NotRequired` is left out where the column holds a null for it.
    """
    if s.dtype.is_nested() or s.dtype.is_temporal() or s.dtype == pl.Null:
        # numpy turns structs into float rows, dates into epoch ints, lists into arrays and nulls into NaN; keep
        # Python objects.
        rows = s.to_list() if optional is None else [without_absent(x, optional) for x in s.to_list()]
        values = np.fromiter(rows, object, len(s))
        return values, (s.is_not_null().to_numpy() if s.null_count() else None)
    if not s.null_count():
        return s.to_numpy(), None
    valid = s.is_not_null().to_numpy()
    if s.dtype.is_numeric():
        s = s.fill_null(0)
    elif s.dtype == pl.Boolean:
        s = s.fill_null(False)
    return s.to_numpy(), valid
