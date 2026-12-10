# float -> int conversions in kernels that raise where CPython does, instead of the hardware cast that turns a
# NaN, an infinity or a value beyond int64 into INT64_MIN. CPython's `int(1e300)` is an exact big int; a kernel
# holds an int64, so a finite value out of range raises OverflowError.
#
# `n ** k` (int n, int k) is an exact int64 power, literal k or not. A kernel types the result once, so a negative
# k (a float in CPython) raises instead, and a result beyond int64 raises OverflowError (CPython gives a big int).
#
# `~flag` on a bool is the int -2 or -1 in CPython and the negation in numba, so a kernel refuses it and the step
# runs in Python, with the reason in its FallbackWarning.
import math
import operator

import numpy as np
from numba.core import types
from numba.extending import overload, register_jitable

_LIMIT = 9223372036854775808.0


@register_jitable
def _checked(x):
    if x != x:
        raise ValueError("cannot convert float NaN to integer")
    if x >= _LIMIT or x < -_LIMIT:
        raise OverflowError("cannot convert float infinity to integer" if abs(x) == math.inf else "float is out of the int64 range")
    return x


def _overload_unary(fn, convert):
    def typing(x):
        if isinstance(x, types.Float):
            return lambda x: np.int64(convert(_checked(x)))

    overload(fn, target="cpu")(typing)


_overload_unary(int, np.trunc)
_overload_unary(math.floor, np.floor)
_overload_unary(math.ceil, np.ceil)
_overload_unary(math.trunc, np.trunc)


@overload(round, target="cpu")
def _round(x, ndigits=None):
    if isinstance(x, types.Float) and (ndigits is None or isinstance(ndigits, (types.Omitted, types.NoneType))):
        return lambda x, ndigits=None: np.int64(np.rint(_checked(x)))


_INT_MIN = np.int64(-9223372036854775808)


@register_jitable
def _checked_mul(a, b):
    if a == -1:
        if b == _INT_MIN:
            raise OverflowError("int power is out of the int64 range")
        return -b
    p = np.int64(np.uint64(a) * np.uint64(b))
    if a != 0 and p // a != b:
        raise OverflowError("int power is out of the int64 range")
    return p


@register_jitable
def _int_power(x, n):
    if n < 0:
        if x == 0:
            raise ZeroDivisionError("0 cannot be raised to a negative power")
        raise ValueError("int ** negative int has no int result; convert one side to float")
    r = np.int64(1)
    while True:
        if n & 1:
            r = _checked_mul(r, x)
        n >>= 1
        if not n:
            return r
        x = _checked_mul(x, x)


def _int_pow(x, n):
    if isinstance(x, types.Integer) and isinstance(n, types.Integer):
        return lambda x, n: _int_power(np.int64(x), np.int64(n))


overload(operator.pow, target="cpu", prefer_literal=True)(_int_pow)
overload(operator.ipow, target="cpu", prefer_literal=True)(_int_pow)


@overload(operator.invert, target="cpu")
def _bool_invert(x):
    if isinstance(x, types.Boolean):
        # Not a TypingError: that only rejects this overload, and numba's own `~` then answers.
        raise TypeError("`~` on a bool is the int -2 or -1 in Python, not its negation: write `not x`")
