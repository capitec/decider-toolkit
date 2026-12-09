# float -> int conversions in kernels that raise where CPython does, instead of the hardware cast that turns a
# NaN, an infinity or a value beyond int64 into INT64_MIN. CPython's `int(1e300)` is an exact big int; a kernel
# holds an int64, so a finite value out of range raises OverflowError.
#
# `n ** k` (int n, int k): CPython gives a float for a negative k (`2 ** -1` is `0.5`) where numba's int power
# gives 0. A literal k >= 0 keeps the exact int power; any other signed k is a float, since a kernel cannot
# type its result by the exponent's value.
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


@register_jitable
def _int_power(x, n):
    r = 1
    while n:
        if n & 1:
            r *= x
        x *= x
        n >>= 1
    return r


@register_jitable
def _float_power(x, n):
    if x == 0 and n < 0:
        raise ZeroDivisionError("0 cannot be raised to a negative power")
    return float(x) ** float(n)


def _int_pow(x, n):
    if isinstance(x, types.Integer) and isinstance(n, types.Integer) and n.signed:
        if isinstance(n, types.IntegerLiteral) and n.literal_value >= 0:
            return lambda x, n: _int_power(x, n)
        return lambda x, n: _float_power(x, n)


overload(operator.pow, target="cpu", prefer_literal=True)(_int_pow)
overload(operator.ipow, target="cpu", prefer_literal=True)(_int_pow)
