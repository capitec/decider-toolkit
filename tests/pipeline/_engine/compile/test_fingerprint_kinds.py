"""Every kind of value the key understands tells two of its values apart; any other kind has no key and is never compiled."""
import dataclasses
import datetime as dt
import enum
import fractions
import functools
import importlib
import math
import random
import re
import types
import warnings
from decimal import Decimal
from zoneinfo import ZoneInfo

import numba
import numpy as np
import polars as pl
import pytest
from llvmlite import ir
from numba import njit, vectorize
from numba import types as numba_types
from numba.core.dispatcher import Dispatcher
from numba.extending import _Intrinsic, intrinsic

from decikit import analytics
from decikit._utils.function_dispatch import Dispatcher as Overloaded
from decikit.exceptions import EngineError, FallbackWarning, HiddenStateWarning
from decikit.pipeline._engine import Engine
from decikit.pipeline._engine.compile import fingerprint, hidden_state
from decikit.pipeline._engine.compile.fingerprint import _FAMILIES, _KINDS, NoContentKey
from decikit.pipeline._engine.compile.njit import compile_call
from decikit.pipeline._engine.params import input as from_column
from decikit.pipeline._engine.params import missing_as, param
from decikit.pipeline._engine.params.declare import MissingAs, ParamSpec
from decikit.pipeline._engine.wiring import resolve
from decikit.pipeline.steps import allow_fallback, flow, helper
from decikit.pipeline.steps import step as as_step

ENGINES = ["interpreted", "stepped", "fused", "polars"]
SHORT, LONG = [("cap", "f8")], [("steps", "f8", (3000,))]


def _doubles(x):
    return x * 2.0


def _triples(x):
    return x * 3.0


def _takes(kind, factor=2.0):
    def scaled(x):
        return x * factor

    scaled.__annotations__ = {"x": kind}
    return scaled


def _overloaded(*overloads):
    made = Overloaded(overloads[0], "scaled")
    for overload in overloads:
        made.register(overload)
    return made


def _intrinsic(width):
    def cast(typingctx, x):
        return width

    return intrinsic(cast)


def _row(value):
    rows = np.zeros(1, LONG)
    rows["steps"][0, 1500] = value
    return rows[0]


def _enum(value):
    return enum.Enum("Tier", {"GOLD": value})


def _class(cap):
    return type("Caps", (), {"__module__": "caps", "CAP": cap})


# A value a step reads and the same thing after an edit, for each way two values of the kind can differ.
PAIRS = {
    int: [(1, 2), (1, True)],
    float: [(1.0, 1.0 + 2**-52), (0.0, -0.0), (1.0, math.inf)],
    complex: [(1 + 1j, 1 - 1j)],
    bool: [(True, False)],
    str: [("a", "b"), ("1", 1)],
    bytes: [(b"a", b"b"), (b"a", "a")],
    type(None): [(None, 0)],
    dt.date: [(dt.date(2026, 1, 1), dt.date(2026, 1, 2))],
    dt.timedelta: [(dt.timedelta(seconds=1), dt.timedelta(milliseconds=1))],
    dt.timezone: [(dt.timezone.utc, dt.timezone(dt.timedelta(hours=2)))],
    ZoneInfo: [(ZoneInfo("Africa/Johannesburg"), ZoneInfo("Africa/Harare"))],
    Decimal: [(Decimal("1.5"), Decimal("1.50"))],
    fractions.Fraction: [(fractions.Fraction(1, 3), fractions.Fraction(2, 3))],
    dt.datetime: [(dt.datetime(2026, 1, 1), dt.datetime(2026, 1, 1, 1)),
                  (dt.datetime(2026, 1, 1), dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)),
                  (dt.datetime(2026, 1, 1), dt.datetime(2026, 1, 1, fold=1))],
    dt.time: [(dt.time(1), dt.time(2)), (dt.time(1), dt.time(1, tzinfo=dt.timezone.utc))],
    slice: [(slice(0, 2), slice(0, 3)), (slice(0, 2), slice(0, 2, 2))],
    tuple: [((1, (2,)), ((1,), 2)), ((1, 2), (1, 2, 2))],
    frozenset: [(frozenset({1}), frozenset({2}))],
    list: [([1, 2], [2, 1])],
    dict: [({"a": 1}, {"a": 2}), ({"a": 1}, {"b": 1})],
    set: [({1}, {2})],
    np.ndarray: [(np.array([1.0]), np.array([2.0])), (np.array([1]), np.array([1], "u8")),
                 (np.zeros((1, 4)), np.zeros((2, 2))), (np.zeros(1, SHORT), np.zeros(1, [("floor", "f8")]))],
    np.recarray: [(np.rec.array([(1.0,)], dtype=SHORT), np.rec.array([(2.0,)], dtype=SHORT))],
    pl.DataFrame: [(pl.DataFrame({"a": [1]}), pl.DataFrame({"a": [2]})),
                   (pl.DataFrame({"a": [1]}), pl.DataFrame({"b": [1]}))],
    re.Pattern: [(re.compile("a"), re.compile("b")), (re.compile("a"), re.compile("a", re.IGNORECASE))],
    types.FunctionType: [(_doubles, _triples)],
    functools._lru_cache_wrapper: [(functools.cache(_doubles), functools.cache(_triples)),
                                   (functools.cache(math.sqrt), functools.cache(math.exp))],
    types.BuiltinFunctionType: [(math.sqrt, math.exp)],
    np.ufunc: [(np.sqrt, np.exp)],
    type(np.where): [(np.where, np.sum)],
    _Intrinsic: [(_intrinsic(8), _intrinsic(16))],
    Dispatcher: [(njit(_doubles), njit(_triples)), (njit(_doubles), njit(_doubles, fastmath=True))],
    Overloaded: [(_overloaded(_takes(int)), _overloaded(_takes(int, 3.0))), (_overloaded(_takes(int)), _overloaded(_takes(float))),
                 (_overloaded(_takes(int)), _overloaded(_takes(int), _takes(float)))],
    enum.Enum: [(_enum(1).GOLD, _enum(2).GOLD)],
    type: [(_class(1.0), _class(2.0)), (Decimal, fractions.Fraction)],
    np.generic: [(np.float64(1.0), np.float32(1.0)), (np.int64(1), np.int64(2)), (_row(1.0), _row(2.0)),
                 (np.datetime64("2026-01-01"), np.datetime64("2026-01-02"))],
    ParamSpec: [(param(1.0), param(2.0))],
    MissingAs: [(missing_as(1.0), missing_as(2.0))],
    np.dtype: [(np.dtype("f8"), np.dtype("f4")), (np.dtype(SHORT), np.dtype([("floor", "f8")]))],
    (ir.Type, numba_types.Type): [(ir.IntType(8), ir.IntType(16)), (numba_types.int64, numba_types.int32)],
}


def _reads(value):
    namespace = {"G": value}
    exec("def step(x: float) -> float:\n    return x if G is None else x + 1.0", namespace)
    return namespace["step"]


def test_every_kind_has_a_pair():
    assert set(PAIRS) == {*_KINDS, *(kind for kind, _ in _FAMILIES)}


@pytest.mark.parametrize("before, after", [
    pytest.param(*pair, id=f"{getattr(kind, '__name__', kind)}-{i}") for kind, pairs in PAIRS.items()
    for i, pair in enumerate(pairs)])
def test_an_edited_value_changes_the_key(before, after):
    assert fingerprint(_reads(before)) == fingerprint(_reads(before)) != fingerprint(_reads(after))


# --- a kind it does not know ------------------------------------------------


class Rate(float):
    def __repr__(self):
        return "Rate"


class Zone(dt.tzinfo):
    def __init__(self, hours):
        self.hours = hours

    def utcoffset(self, when):
        return dt.timedelta(hours=self.hours)

    def __repr__(self):
        return "Zone()"


@dataclasses.dataclass(repr=False)
class Capper:
    cap: float

    def __call__(self, x):
        return min(x, self.cap)


def _module(factor):
    module = types.ModuleType("rates")

    @vectorize
    def uplift(x):
        return x * factor

    module.uplift, module.capper = uplift, Capper(factor)
    return module


def _inherits(cap):
    return type("Gold", (_class(cap),), {"__module__": "caps"})


def _property(cap):
    class Caps:
        @property
        def cap(self):
            return cap

    return Caps


def _closes_over(cap):
    class Caps:
        def cap(self):
            return cap

    return Caps


def _capped(x: float, cap: float = param(1.0), on: bool = param(True)) -> float:
    return min(x * 10.0, cap) if on else x


def _bound(**values):
    return as_step(_capped).with_defaults(**values)


# (what the step computes, the global, the global after an edit)
UNKNOWN = {
    "a float subclass": ("x * G", Rate(1.0), Rate(2.0)),
    "a masked array": ("1.0 if G.mask[0] else 0.0", np.ma.masked_array([1.0], mask=[0]), np.ma.masked_array([1.0], mask=[1])),
    "a @vectorize function": ("G(x)", _module(2.0).uplift, _module(3.0).uplift),
    "a @vectorize function of a module": ("G.uplift(x)", _module(2.0), _module(3.0)),
    "a callable object of a module": ("G.capper(x)", _module(0.25), _module(0.5)),
    "a time of one's own zone": ("G.utcoffset().seconds", dt.datetime(2026, 1, 1, tzinfo=Zone(1)),
                                 dt.datetime(2026, 1, 1, tzinfo=Zone(2))),
}
# The same, for kinds it does know but once told apart by less than they hold.
KNOWN = {
    "one row of a structured array": ("G['steps'][1500]", _row(1.0), _row(2.0)),
    "structured columns swapped": ("G['cap'][0]", np.array([(1.0, 2.0)], [("cap", "f8"), ("floor", "f8")]),
                                   np.array([(1.0, 2.0)], [("floor", "f8"), ("cap", "f8")])),
    "a step bound to a value": ("G(x)", _bound(cap=2.0), _bound(cap=3.0)),
    "a step bound to a param": ("G(x)", _bound(cap=param(2.0)), _bound(cap=param(3.0))),
}
# The same, for what the key leaves out: numba compiles none of it, so each step must run its own Python.
LEFT_OUT = {
    "a constant a class inherits": ("x + G.CAP", _inherits(2.0), _inherits(3.0)),
    "a property": ("x + G().cap", _property(2.0), _property(3.0)),
    "a value a method closes over": ("x + G().cap()", _closes_over(2.0), _closes_over(3.0)),
}


def _computes(body, value):
    namespace = {"G": value}
    exec(f"def priced(x: float) -> float:\n    return float({body})", namespace)
    return namespace["priced"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", [*UNKNOWN, *KNOWN, *LEFT_OUT])
@pytest.mark.filterwarnings("ignore")
def test_a_step_never_answers_with_the_code_of_another(name, engine):
    body, before, after = {**UNKNOWN, **KNOWN, **LEFT_OUT}[name]
    for value in (before, after):
        step = _computes(body, value)
        exe = flow(step, name="p").compile(engine)
        assert exe.run({"x": 1.0})["priced"] == step(1.0)
        assert exe.run(pl.DataFrame({"x": [1.0]}))["priced"].to_list() == [step(1.0)]


@pytest.mark.parametrize("body, holds", [("doubled(x) + G.CAP", _inherits), ("doubled(x) + G", Rate)],
                         ids=["numba refuses it", "it has no key"])
def test_a_step_that_falls_back_keeps_its_own_data_and_its_compiled_helper(body, holds):
    @helper(signatures=[((float,), float)])
    def doubled(x: float) -> float:
        return x * 2.0

    for cap in (2.0, 3.0):
        step = _computes(body, holds(cap))
        step.__globals__["doubled"] = doubled
        _, fn, reason, _ = compile_call(resolve(flow(step, name="p")).calls[0].node)
        assert reason is not None and isinstance(fn.__globals__["doubled"], Dispatcher)
        assert fn(1.0) == step(1.0) == 2.0 + cap


def test_a_step_whose_helper_has_no_key_runs_its_own_function():
    step = _computes("G(x)", helper(signatures=[((float,), float)])(_computes("x * G", Rate(2.0))))
    _, fn, reason, _ = compile_call(resolve(flow(step, name="p")).calls[0].node)
    assert fn is step and "reads Rate `G`" in reason and fn(1.0) == 2.0


def test_a_bound_step_is_keyed_by_the_values_a_call_of_it_uses():
    def key(**values):
        return fingerprint(_computes("G(x)", _bound(**values)))

    assert key(cap=2.0) == key(cap=2.0) != key(cap=3.0)
    assert key(cap=param(2.0)) != key(cap=param(3.0))
    assert key(on=param(True)) != key(on=param(False)) != key()
    assert key(cap=2.0, on=False) == key(on=False, cap=2.0)
    # A direct call takes its inputs from the caller, not from the columns they are wired to.
    assert key(x=from_column("income")) == key(x=from_column("debt")) == key()
    with pytest.raises(NoContentKey, match="reads Rate `G`"):
        key(cap=Rate(1.0))


@pytest.mark.parametrize("name", UNKNOWN)
def test_an_unknown_kind_has_no_key(name):
    body, value, _ = UNKNOWN[name]
    with pytest.raises(NoContentKey, match="which compiled code cannot follow when it changes"):
        fingerprint(_computes(body, value))


def test_the_step_runs_in_python_with_a_warning_that_says_what_it_reads():
    step = _computes("G(x)", _module(2.0).uplift)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HiddenStateWarning)
        with pytest.warns(FallbackWarning) as caught:
            exe = flow(step, name="p").compile("fused")
            assert exe.run(pl.DataFrame({"x": [1.0, 2.0]}))["priced"].to_list() == [2.0, 4.0]
    message = ("p/priced runs in Python, row by row: reads DUFunc `G` (module global in <string>:1), which compiled code "
               "cannot follow when it changes; read a number, text, tuple or numpy array, or take it as a param()")
    assert any(str(w.message).startswith(message) for w in caught)
    assert list(exe.fallbacks()) == ["p/priced"]


@pytest.mark.filterwarnings("ignore")
def test_nothing_of_it_is_written_to_the_disk_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "prices_on_disk.py").write_text(
        "from numba import vectorize\n\n\n@vectorize\ndef uplift(x):\n    return x * 2.0\n\n\n"
        "def priced(x: float) -> float:\n    return float(uplift(x))\n\n\n"
        "def plain_twin_of_priced(x: float) -> float:\n    return x * 2.25\n")
    steps = importlib.import_module("prices_on_disk")
    exe = flow(steps.priced, steps.plain_twin_of_priced, name="p").compile("stepped")
    assert exe.run({"x": 1.0})["priced"] == 2.0
    saved = [p.name for p in (tmp_path / "cache").rglob("*")]
    assert any(".plain_twin_of_priced" in name for name in saved)
    assert not any(".priced" in name for name in saved)


def test_strict_compile_refuses_it_and_allow_fallback_accepts_it():
    step = _computes("G(x)", _module(2.0).uplift)
    with pytest.raises(EngineError, match="reads DUFunc `G`"):
        Engine.resolve("fused")(strict_compile=True).bind(flow(step, name="p")).fallbacks()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HiddenStateWarning)
        warnings.simplefilter("error", FallbackWarning)
        exe = flow(allow_fallback(step), name="p").compile("fused")
        assert exe.run({"x": 1.0})["priced"] == 2.0


# --- decikit's own functions ----------------------------------------------------


@pytest.mark.parametrize("name", [n for n in analytics.__all__ if isinstance(getattr(analytics, n), Overloaded)])
def test_a_function_of_decikit_analytics_has_a_key_and_is_not_hidden_state(name):
    for body, value in ((f"G.{name}(x)", analytics), ("G(x)", getattr(analytics, name))):
        step = _computes(body, value)
        assert fingerprint(step) == fingerprint(_computes(body, value)) and hidden_state(step) == []


def test_a_settings_object_of_decikit_is_keyed_by_its_fields():
    def reads(value):
        return _computes("x * G.n_bins", value)

    five, ten = reads(analytics.QuantileBinning(5)), reads(analytics.QuantileBinning(10))
    assert fingerprint(five) == fingerprint(reads(analytics.QuantileBinning(5))) != fingerprint(ten)
    assert hidden_state(five) == []
    with pytest.raises(NoContentKey, match="reads SequentialStep `G`"):  # a flow answers with more than its functions
        fingerprint(reads(flow(_capped, name="p")))


def test_strict_compile_accepts_a_declared_fallback_that_calls_one():
    step = allow_fallback(_computes("G.lending.instalment(x, 0.01, 12)", analytics))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exe = Engine.resolve("fused")(strict_compile=True).bind(flow(step, name="p"))
        assert exe.run({"x": 1000.0})["priced"] == step(1000.0)


# --- what a library holds -----------------------------------------------------


def _polars(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("x") + pl.lit(1))


def _polars_csv(df: pl.DataFrame) -> pl.DataFrame:
    return pl.read_csv(b"x\n1")


def _numpy_draw(x: float) -> float:
    return x + 0.0 * np.random.normal(x, 0.0)


def _random_draw(x: float) -> float:
    return x + 0.0 * random.random()


@pytest.mark.parametrize("fn", [_polars, _polars_csv, _numpy_draw, _random_draw], ids=lambda f: f.__name__)
def test_a_callable_object_or_method_a_library_holds_is_keyed_by_its_name(fn):
    assert fingerprint(fn) == fingerprint(fn)


def test_a_step_drawing_random_numbers_still_compiles():
    assert flow(_numpy_draw, _random_draw, name="p").compile("fused").fallbacks() == {}
