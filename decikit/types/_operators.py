# float -> int conversions in kernels that raise where CPython does, instead of the hardware cast that turns a
# NaN, an infinity or a value beyond int64 into INT64_MIN. CPython's `int(1e300)` is an exact big int; a kernel
# holds an int64, so a finite value out of range raises OverflowError.
#
# `n ** k` (int n, int k) is an exact int64 power, literal k or not. A kernel types the result once, so a negative
# k (a float in CPython) raises instead, and a result beyond int64 raises OverflowError (CPython gives a big int).
#
# `~flag` on a bool is the int -2 or -1 in CPython and the negation in numba. `StepCompiler`, the pipeline decikit
# compiles a step or a helper with, refuses it, so the step runs in Python, with the reason in its FallbackWarning.
# It is not an overload: a user's own @njit function keeps numba's `~`.
#
# numba casts what a step stores in a list, set or dict, or looks up in one, to the type the container was built
# with, so `[0] * n` cuts a float to an int. `StepCompiler` refuses a cast that can change the number. A float
# looked up in an int set is an overload instead, so `term in {12, 24, 36}` compiles, and is exact.
import math
import operator

import numpy as np
from numba.core import ir, types
from numba.core.compiler import CompilerBase, DefaultPassBuilder
from numba.core.compiler_machinery import AnalysisPass, register_pass
from numba.core.errors import NumbaTypeError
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


overload(operator.pow, target="cpu", prefer_literal=True)(_int_pow)
overload(operator.ipow, target="cpu", prefer_literal=True)(_int_pow)


def _plain(t):
    return t.type if isinstance(t, types.Optional) else t


@overload(operator.contains, target="cpu")
def _float_in_int_set(s, x):
    if not (isinstance(s, types.Set) and isinstance(s.dtype, types.Integer) and isinstance(_plain(x), types.Float)):
        return None
    if isinstance(x, types.Optional):
        return lambda s, x: x is not None and x + 0.0 in s  # the sum is a plain float
    return lambda s, x: -_LIMIT <= x < _LIMIT and np.int64(x) == x and np.int64(x) in s


def _changes(value, held):
    # Whether numba's cast of a `value` to the `held` type of a container can give another number.
    value, held = _plain(value), _plain(held)
    if isinstance(value, types.BaseTuple) and isinstance(held, types.BaseTuple):
        return any(map(_changes, value.types, held.types))
    return (isinstance(value, types.Float) and isinstance(held, types.Integer)
            or isinstance(value, types.Number) and isinstance(held, types.Boolean))


def _container_casts(inst, typemap, calltypes):
    # (container, type, type numba casts it to) of what a statement stores in or looks up in a list, set or dict.
    def of(var):
        return typemap[var.name]

    e = inst.value if isinstance(inst, ir.Assign) else inst
    op, uses = getattr(e, "op", None), []
    if isinstance(e, ir.SetItem):
        uses = [(of(e.target), of(e.index), of(e.value))]
    elif isinstance(e, ir.StaticSetItem):
        uses = [(of(e.target), of(e.index_var), of(e.value))]
    elif op == "build_map":
        uses = [(of(inst.target), of(k), of(v)) for k, v in e.items]
    elif op == "getitem":
        uses = [(of(e.value), of(e.index), None)]
    elif op == "binop" and e.fn is operator.contains:
        uses = [(of(e.lhs), of(e.rhs), None)]
    elif op == "inplace_binop" and e.fn is operator.iadd:
        uses = [(of(e.lhs), None, getattr(of(e.rhs), "dtype", None))]
    elif op == "call" and isinstance(of(e.func), types.BoundFunction):
        # `get`, `pop`, `setdefault` and `update` of a dict; numba retypes a list or a set for its methods.
        args = [of(a) for a in e.args]
        if args and isinstance(args[0], types.DictType):
            args = [args[0].key_type, args[0].value_type]
        uses = [(of(e.func).this, *[*args, None, None][:2])]
    for box, key, value in uses:
        if isinstance(box, types.DictType):
            yield from ((box, key, box.key_type), (box, value, box.value_type))
        elif isinstance(box, types.List) and op != "call":
            yield box, value, box.dtype
        elif op == "binop" and isinstance(box, types.Set):
            # The signature: the overload above takes a float as it is, numba's own `in` casts it.
            yield box, key, calltypes[e].args[1]


@register_pass(mutates_CFG=False, analysis_only=True)
class _RefuseOtherAnswers(AnalysisPass):
    _name = "decikit_refuse_other_answers"

    def __init__(self):
        AnalysisPass.__init__(self)

    def run_pass(self, state):
        # A NumbaError, so the step falls back to Python also when it compiles on first use (one with a param table).
        for block in state.func_ir.blocks.values():
            for expr in block.find_exprs("unary"):
                if expr.fn is operator.invert and isinstance(_plain(state.typemap[expr.value.name]), types.Boolean):
                    raise NumbaTypeError("`~` on a bool is the int -2 or -1 in Python, not its negation: write `not x`")
            for inst in block.body:
                for box, value, held in _container_casts(inst, state.typemap, state.calltypes):
                    if _changes(value, held):
                        raise NumbaTypeError(f"a {value} stored or looked up in a {box} is cast to {held}, which can "
                                             "change it: build the container with the type it will hold, as in "
                                             "`[0.0] * n`")
        return False


class StepCompiler(CompilerBase):
    def define_pipelines(self):
        pm = DefaultPassBuilder.define_nopython_pipeline(self.state)
        pm.add_pass_after(_RefuseOtherAnswers, NopythonTypeInference)
        pm.finalize()
        return [pm]
