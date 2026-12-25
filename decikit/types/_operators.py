# float -> int conversions in kernels that raise where CPython does, instead of the hardware cast that turns a
# NaN, an infinity or a value beyond int64 into INT64_MIN. CPython's `int(1e300)` is an exact big int; a kernel
# holds an int64, so a finite value out of range raises OverflowError.
#
# `n ** k` (int n, int k) is an exact int64 power, literal k or not. A kernel types the result once, so a negative
# k (a float in CPython) raises instead, and a result beyond int64 raises OverflowError (CPython gives a big int).
# The builtin `pow` and `math.pow` are numba functions of their own, so they are registered too. With an int exponent
# numba squares a float repeatedly, which drifts a few ulps from the libm `pow` CPython calls.
#
# `~flag` on a bool is the int -2 or -1 in CPython and the negation in numba. `StepCompiler`, the pipeline decikit
# compiles a step or a helper with, refuses it, so the step runs in Python, with the reason in its FallbackWarning.
# It is not an overload: a user's own @njit function keeps numba's `~`.
import math
import operator

import numpy as np
from numba.core import types
from numba.core.compiler import CompilerBase, DefaultPassBuilder
from numba.core.compiler_machinery import AnalysisPass, register_pass
from numba.core.typed_passes import NopythonTypeInference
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


for _op in (operator.pow, operator.ipow, pow):
    overload(_op, target="cpu", prefer_literal=True)(_int_pow)


@overload(math.pow, target="cpu")
def _math_pow(x, n):
    if not (isinstance(x, (types.Integer, types.Float)) and isinstance(n, types.Integer)):
        return None

    def impl(x, n):
        if x == 0 and n < 0:   # numba raises here too; libm answers inf
            raise ZeroDivisionError("0.0 cannot be raised to a negative power")
        return math.pow(float(x), float(n))

    return impl


@overload(pow, target="cpu")
def _builtin_pow(x, n):
    if isinstance(x, types.Float) and isinstance(n, types.Integer):
        return lambda x, n: math.pow(x, n)


@register_pass(mutates_CFG=False, analysis_only=True)
class _RefuseBoolInvert(AnalysisPass):
    _name = "decikit_refuse_bool_invert"

    def __init__(self):
        AnalysisPass.__init__(self)

    def run_pass(self, state):
        for block in state.func_ir.blocks.values():
            for expr in block.find_exprs("unary"):
                t = state.typemap[expr.value.name]
                t = t.type if isinstance(t, types.Optional) else t
                if expr.fn is operator.invert and isinstance(t, types.Boolean):
                    # A TypeError, so the step falls back to Python rather than failing the bind.
                    raise TypeError("`~` on a bool is the int -2 or -1 in Python, not its negation: write `not x`")
        return False


class StepCompiler(CompilerBase):
    def define_pipelines(self):
        pm = DefaultPassBuilder.define_nopython_pipeline(self.state)
        pm.add_pass_after(_RefuseBoolInvert, NopythonTypeInference)
        pm.finalize()
        return [pm]
