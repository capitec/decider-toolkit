# Constructs numba compiles to a plainly wrong answer, refused while it types a step: the step runs in Python, with
# the reason in its FallbackWarning. One row per construct. A difference of rounding or range does not belong here.
#
# The rows are overloads for a target of their own, `Step`, which only `StepCompiler` compiles for, so a user's own
# @njit function, and numba's own code, keep numba's answers. numba documents neither the three registries nor the
# `target` and `subtarget` of a target context: run `test_refused.py` on every numba upgrade.
import operator

from numba.core import types
from numba.core.compiler import Compiler
from numba.core.decorators import jit
from numba.core.errors import UnsupportedBytecodeError
from numba.core.registry import CPUDispatcher
from numba.core.target_extension import CPU, dispatcher_registry, jit_registry, target_registry
from numba.extending import overload

from decikit.types.decimal._numba import DecimalType


class Step(CPU):
    """The CPU, for the body of a step or a `@helper`."""


target_registry["decikit_step"] = Step
dispatcher_registry[Step] = CPUDispatcher
jit_registry[Step] = jit


class StepCompiler(Compiler):
    """numba's own pipeline, resolving calls for `Step`: `njit(fn, pipeline_class=StepCompiler)`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        context = self.state.targetctx  # a copy numba makes per compile
        copy = context.subtarget

        def subtarget(**kws):
            # numba lowers the step with a copy, and compiles code of its own with that: `~mask` becomes a function of
            # one bool, which is not the step's.
            plain = copy(**kws)
            plain.target = CPU
            del plain.subtarget
            return plain

        context.target, context.subtarget = Step, subtarget


class NotCompiled(UnsupportedBytecodeError):
    """A step uses a construct a kernel answers wrongly, so it runs in Python."""

    # Not a NumbaError: after one of those numba goes on to its own implementation, the wrong one.
    def __init__(self, write):
        Exception.__init__(self, write)


def _refuse(op, wrong, write):
    def typing(*args, **kws):
        if wrong(*args, *kws.values()):
            raise NotCompiled(write)

    overload(op, target="decikit_step")(typing)


def _plain(t):
    return t.type if isinstance(t, types.Optional) else t


def _cut(value, held):
    # Whether numba's cast of a `value` to the `held` type of a container can give another number.
    value, held = _plain(value), _plain(held)
    if isinstance(value, types.BaseTuple) and isinstance(held, types.BaseTuple):
        return any(map(_cut, value.types, held.types))
    return (isinstance(value, types.Float) and isinstance(held, types.Integer)
            or isinstance(value, types.Number) and isinstance(held, types.Boolean))


_refuse(operator.invert, lambda x: isinstance(_plain(x), types.Boolean),
        "`~` on a bool is the int -2 or -1 in Python, not its negation: write `not x`")

_LOOKUP = ("a number looked up in a set or dict of ints or bools is cut to that type first, so 12.9 is found in "
           "{12, 24}: write the members as floats, `x in {12.0, 24.0}`")
_refuse(operator.contains, lambda box, x: isinstance(box, types.Set) and _cut(x, box.dtype)
        or isinstance(box, types.DictType) and _cut(x, box.key_type), _LOOKUP)
for _op in (operator.getitem, operator.delitem):
    _refuse(_op, lambda box, k: isinstance(box, types.DictType) and _cut(k, box.key_type), _LOOKUP)

_STORE = ("a number stored in a list or dict of ints or bools is cut to that type, so 2.75 becomes 2: start it with "
          "the type it will hold, `[0.0] * n` for floats")
_refuse(operator.setitem, lambda box, k, v: isinstance(box, types.List) and _cut(v, box.dtype)
        or isinstance(box, types.DictType) and (_cut(k, box.key_type) or _cut(v, box.value_type)), _STORE)
_refuse(operator.iadd, lambda xs, more: isinstance(xs, types.List) and _cut(getattr(more, "dtype", xs.dtype), xs.dtype),
        _STORE)

_refuse(operator.contains, lambda box, x: isinstance(box, types.RangeType) and isinstance(_plain(x), DecimalType),
        "a kernel never finds a Decimal in a range: write `0 <= x < n`")


def _no_text(*written):
    return lambda *args: not all(isinstance(types.unliteral(t), written) for t in args)


_TEXT = ("a kernel cannot write this value as text, only a placeholder: compare the value itself, and give it to an "
         "error beside the text, `ValueError(\"too low\", x)`")
_refuse(str, _no_text(types.Integer, types.Boolean, types.UnicodeType, types.UnicodeCharSeq), _TEXT)
_refuse(repr, _no_text(types.Integer, types.Boolean), _TEXT)
