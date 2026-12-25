"""Run one step in Python and compiled over made-up records; report the first record whose answers differ."""
from __future__ import annotations

import decimal
import math
import random
import sys
from copy import deepcopy
from types import CodeType
from typing import Any, Callable, Iterator, get_args

from numba.core.dispatcher import Dispatcher

from decikit.pipeline import InterpretedEngine, SteppedEngine
from decikit.pipeline._engine.compile import compile_call
from decikit.pipeline._engine.types import columnar_item, item_schema, text_as_str
from decikit.pipeline.ir import CallNode, NullPolicy, base_annotation, decimal_info
from decikit.types.nested import struct_item

RECORDS = 200
# ponytail: a value the step never expected (a negative count) can loop for ever; stop after this many Python lines.
MAX_LINES = 200_000
_COMPILE = Dispatcher._compile_for_args.__code__


def first_difference(node: CallNode) -> tuple[dict, Any, Any] | str | None:
    """`(record, python, compiled)`, why the step was not compared, or `None` when every answer agrees."""
    if not isinstance(compile_call(node)[1], Dispatcher):
        return None  # it runs in Python on every engine
    fn = getattr(node.fn, "py_func", node.fn)
    constants = [*_constants(fn.__code__, fn.__globals__), *(p.default for p in node.params), *(v for _, v in node.consts)]
    pools = {}
    for i in node.inputs or ():
        pool = _values(i.annotation, constants)
        if not pool:
            return f"no values for input {i.name!r} of type {i.annotation}"
        pools[i.name] = pool if i.null_policy is NullPolicy.REQUIRED else [*pool, None]
    python, compiled = InterpretedEngine().bind(node), SteppedEngine().bind(node)
    names = [o.name for o in node.outputs or ()]
    pick, compared, refusal = random.Random(0), False, ""
    for _ in range(RECORDS):
        record = {name: pick.choice(pool) for name, pool in pools.items()}
        given = deepcopy(record)   # a step may change its input
        try:
            out = _bounded(lambda: python.run(given))
        except Exception as e:  # Python refuses the value: `crash_probe`'s finding, and there is no answer to compare
            refusal = _shown(e)
            continue
        want, compared = {n: out[n] for n in names}, True
        try:
            out = compiled.run(record)
            got = {n: out[n] for n in names}
        except Exception as e:
            got = _shown(e)
        if not _same(want, got):
            return record, want, got
    return None if compared else f"Python refuses every value made for it, the last with {refusal}"


def _shown(e: Exception) -> str:
    return f"{type(e).__name__}: {' '.join(str(e).split())[:200]}"


def _constants(code: CodeType, names: dict[str, Any]) -> Iterator[Any]:
    for c in (*code.co_consts, *(names.get(n) for n in code.co_names)):
        if isinstance(c, CodeType):
            yield from _constants(c, names)
        elif isinstance(c, (tuple, frozenset)):
            yield from c
        else:
            yield c


def _values(annotation: Any, constants: list[Any]) -> list[Any]:
    """Ordinary values of a declared type, plus the step's own constants and their neighbours; none for a type it can't make."""
    t = base_annotation(text_as_str(annotation))
    numbers = [c for c in constants if type(c) in (int, float) and abs(c) < 1e6]
    if info := decimal_info(annotation):
        return [decimal.Decimal(str(v)).quantize(decimal.Decimal(1).scaleb(-info.scale)) for v in (0, 1, -2.5, 99.99, *numbers)]
    if t is float:
        return [math.nan, 0.0, 1.0, -1.0, 0.1, 2.5, 1234.56, *(c + d for c in numbers for d in (0.0, 0.5))]
    if t is int:
        return [0, 1, 2, 5, -1, *(int(c) + d for c in numbers for d in (-1, 0, 1))]
    if t is bool:
        return [True, False]
    if t is str:
        return ["", "abc", *(c for c in constants if isinstance(c, str) and len(c) < 40)]
    many = columnar_item(annotation)
    if (item := many or struct_item(t)) is None:
        return []
    fields = {name: _values(a, constants) for name, a in item_schema(item)}
    if not all(fields.values()):
        return []
    for name, a in item_schema(item):
        fields[name] += [None] * (type(None) in get_args(a))
    pick = random.Random(1)
    items = [{name: pick.choice(pool) for name, pool in fields.items()} for _ in range(18)]
    return [items[k:k + k % 4] for k in range(12)] if many else items


def _bounded(call: Callable[[], Any]) -> Any:
    left, compiling = MAX_LINES, False

    def trace(frame, event, arg):
        nonlocal left, compiling
        if frame.f_code is _COMPILE:   # numba compiling a function the step calls runs far more lines than the step
            compiling = event != "return"
        elif compiling:
            return None
        left -= event == "line"
        if left < 0:
            raise RuntimeError(f"it ran more than {MAX_LINES} lines")
        return trace

    old = sys.gettrace()
    sys.settrace(trace)
    try:
        return call()
    finally:
        sys.settrace(old)


def _same(a: Any, b: Any) -> bool:
    # A kernel may differ in the last digits of a float; anything visible is a finding.
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isnan(a) and math.isnan(b) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b
