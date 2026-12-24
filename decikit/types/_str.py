# `str(x)`, `repr(x)` and f-strings in a kernel. numba's versions accept every type, and answer the constant
# "<object type:float64>" for one they cannot format.
#
# The digits of an int are an overload: numba sizes them with a log10 that rounds up just below a power of ten, so
# from 999999999999999 on the text could start with a stray character. Any other type numba does not write as Python
# does (a float, a Decimal, a `Text`, a tuple, a `T | None`) is refused by a pass of `StepCompiler`, so the step runs
# in Python, with the reason in its FallbackWarning. It is not an overload, which would stop a user's own @njit
# function that formats a float from compiling.
#
# Text a step builds only to `raise` is left as numba writes it: refusing that would send every step that checks its
# inputs to Python for the wording of an error.
import numpy as np
from numba.core import ir, types
from numba.core.compiler_machinery import AnalysisPass, register_pass
from numba.core.dispatcher import Dispatcher
from numba.core.errors import NumbaTypeError
from numba.extending import overload

_BILLION = np.uint64(10**9)

# The types whose text in a kernel is Python's.
_WRITTEN = {str: (types.Integer, types.Boolean, types.UnicodeType, types.StringLiteral, types.UnicodeCharSeq),
            repr: (types.Integer, types.Boolean)}


def _int_text(object):
    if not isinstance(object, types.Integer):
        return None

    def impl(object):
        n = np.uint64(object) if object >= 0 else np.uint64(0) - np.uint64(object)
        high, low = n // _BILLION, n % _BILLION
        text = low.__str__() if high == 0 else high.__str__() + (low + _BILLION).__str__()[1:]
        return text if object >= 0 else "-" + text

    return impl


overload(str, target="cpu")(_int_text)
overload(repr, target="cpu")(_int_text)


@register_pass(mutates_CFG=False, analysis_only=True)
class RefuseUnwritten(AnalysisPass):
    _name = "decikit_refuse_unwritten"

    def __init__(self):
        AnalysisPass.__init__(self)

    def run_pass(self, state):
        def of(var):
            return state.typemap[var.name]

        def writer(t):
            return next((fn for fn in _WRITTEN if getattr(t, "typing_key", None) is fn), None)

        for block in state.func_ir.blocks.values():
            if isinstance(block.terminator, ir.DynamicRaise):
                continue
            for call in block.find_exprs("call"):
                args = [of(v) for v in (*call.args, *dict(call.kws).values(), *filter(None, [call.vararg]))]
                fn = writer(of(call.func))
                bad = [f"a {t}" for t in args if fn and not isinstance(t, _WRITTEN[fn])]
                bad += ["every value another function hands them" for t in args if writer(t)]   # `map(str, xs)`
                if bad:
                    raise NumbaTypeError(f"`str`, `repr` and f-strings in a kernel do not write {bad[0]} as Python does")
        return False


@register_pass(mutates_CFG=False, analysis_only=True)
class CompileClosuresAsSteps(AnalysisPass):
    # numba compiles a lambda passed to `sorted` or `map` on its own, with its default pipeline.
    _name = "decikit_compile_closures_as_steps"

    def __init__(self):
        AnalysisPass.__init__(self)

    def run_pass(self, state):
        for block in state.func_ir.blocks.values():
            for inst in block.find_insts(ir.Assign):
                v = inst.value
                if (isinstance(v, ir.Global) and isinstance(v.value, Dispatcher)
                        and v.value is not state.func_id.func.__globals__.get(v.name)):
                    v.value._compiler.pipeline_class = type(state.pipeline)
        return False
