# Operators on `Optional(T)`, the numba type of a `T | None` in a kernel, that answer as Python does when it is None.
#
# numba unwraps an optional for every operator but `is None`, so a None raised TypeError in `grade == 1`, `not flag`
# and `if flag:`, and `flag is True` was the constant False. Here None equals only None, is false, and is in a
# container only if the container holds a None. Order and arithmetic on a None raise TypeError in Python too, so
# they keep numba's.
#
# numba tries overloads in the order they are registered, and retries each with the optional unwrapped before it
# tries the next. So the decimal and text `_operators` import this module: these must come first.
import operator

from numba.core import types
from numba.core.errors import UnsupportedBytecodeError
from numba.extending import overload
from numba.typed.typedobjectutils import _nonoptional as _value

from decikit.types.text._numba import SpanType

_NUMBER_LITERALS = (types.IntegerLiteral, types.BooleanLiteral)


def _overload_same(op, opposite):
    def same(a, b):
        optional = [isinstance(t, types.Optional) for t in (a, b)]
        if not any(optional) or isinstance(a, types.NoneType) or isinstance(b, types.NoneType):
            return None  # numba answers an optional against a literal None
        if isinstance(a, _NUMBER_LITERALS) or isinstance(b, _NUMBER_LITERALS):
            return None  # asked again without the literal, so one body is compiled per type
        inner = [t.type if o else t for t, o in zip((a, b), optional)]
        if any(isinstance(t, types.UnicodeType) for t in inner) and any(isinstance(t, SpanType) for t in inner):
            # Not a NumbaError: numba would go on to its own str overload, which answers False.
            raise UnsupportedBytecodeError("a Text that can be None compares in a kernel with a str literal, a "
                                           "module-level str constant or a param(), one at a time")
        if all(optional):
            return lambda a, b: op(_value(a), _value(b)) if a is not None and b is not None else a is None and b is None
        if optional[0]:
            return lambda a, b: a is not None and op(_value(a), b)
        return lambda a, b: b is not None and op(a, _value(b))

    def other(a, b):
        if same(a, b) is not None:
            return lambda a, b: not op(a, b)

    # A span compares with a str literal only, so the literal has to reach the inner comparison.
    overload(op, target="cpu", prefer_literal=True)(same)
    overload(opposite, target="cpu", prefer_literal=True)(other)


_overload_same(operator.eq, operator.ne)
_overload_same(operator.is_, operator.is_not)


@overload(bool, target="cpu")
def _bool(x):
    if isinstance(x, types.Optional):
        return lambda x: x is not None and bool(_value(x))


@overload(operator.not_, target="cpu")
def _not(x):
    if isinstance(x, types.Optional):
        return lambda x: not bool(x)


@overload(operator.contains, target="cpu")
def _contains(box, x):
    # These hold no None. A list and a tuple can: numba compares `x` with each item by the `==` above.
    if isinstance(x, types.Optional) and isinstance(box, (types.Set, types.DictType, types.RangeType)):
        return lambda box, x: x is not None and _value(x) in box


@overload(operator.neg, target="cpu")
def _neg(x):
    # numba types `-flag` as an unsigned byte, 255 for True, when the flag is optional.
    if isinstance(x, types.Optional) and isinstance(x.type, types.Boolean):
        return lambda x: -_value(x)
