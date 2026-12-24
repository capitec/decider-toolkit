"""Compiled code keeps the values its content key was computed from, whichever signature is compiled later."""
import functools
import importlib
import inspect
import sys
import types
from collections import namedtuple
from typing import TypedDict

import numpy as np
import polars as pl
import pytest
from numba import njit

from decikit.pipeline.steps import flow, helper
from decikit.pipeline._engine.compile import fingerprint, jit
from decikit.pipeline._engine.compile.fingerprint import snapshot
from decikit.types import Columnar

ENGINES = ("interpreted", "stepped", "fused", "polars")
THIS = sys.modules[__name__]


class Txn(TypedDict):
    amount: float


Caps = namedtuple("Caps", "limits scale")

CAP = 10.0
LIMITS = np.array([10.0, 1.0])
LARGE = np.full(200_000, 10.0)  # above 1 MB numba reads an array where it lies, instead of copying it
CAPS = Caps(np.array([10.0]), 1.0)
RECORD = np.array([(10.0, 1)], dtype=[("cap", "f8"), ("n", "i8")])[0]
config = types.ModuleType("config")
config.CAP = 10.0
config.regional = types.ModuleType("config.regional")
config.regional.CAP = 10.0
config.regional.config = config


def _capture():
    cap = 10.0

    def read(x):
        return x * cap

    def edit(value):
        nonlocal cap
        cap = value

    return read, edit


_captured, _edit_captured = _capture()

READERS = {
    "global": (lambda x: x * CAP, lambda v: setattr(THIS, "CAP", v)),
    "array": (lambda x: x * LIMITS[0], lambda v: LIMITS.__setitem__(0, v)),
    "large array": (lambda x: x * LARGE[0], lambda v: LARGE.__setitem__(0, v)),
    "array in a namedtuple": (lambda x: x * CAPS.limits[0], lambda v: CAPS.limits.__setitem__(0, v)),
    "array record": (lambda x: x * RECORD["cap"], lambda v: RECORD.__setitem__("cap", v)),
    "module attribute": (lambda x: x * config.CAP, lambda v: setattr(config, "CAP", v)),
    "module attribute by string": (lambda x: x * getattr(config, "CAP"), lambda v: setattr(config, "CAP", v)),
    "submodule attribute": (lambda x: x * config.regional.CAP, lambda v: setattr(config.regional, "CAP", v)),
    "closure variable": (_captured, _edit_captured),
}


@pytest.mark.parametrize("read, edit", READERS.values(), ids=READERS)
def test_a_signature_compiled_after_an_edit_keeps_the_values_of_its_key(read, edit):
    key, compiled = jit(read)
    assert compiled(1.0) == 10.0
    edit(20.0)
    try:
        edited_key, edited = jit(read)
        assert (compiled(1.0), compiled(np.float32(1.0))) == (10.0, 10.0)
        assert edited_key != key and edited(1.0) == 20.0
    finally:
        edit(10.0)
    assert jit(read) == (key, compiled)


@pytest.mark.parametrize("read, edit", READERS.values(), ids=READERS)
def test_a_snapshot_has_the_key_of_its_function(read, edit):
    copy = snapshot(read)
    assert fingerprint(copy) == fingerprint(read)
    before = fingerprint(copy)
    edit(20.0)
    try:
        assert fingerprint(copy) == before != fingerprint(read)
    finally:
        edit(10.0)


class Scaled:
    def score(self, x: float = 1.0) -> float:
        return x * 2.0


def test_a_bound_method_is_still_refused():
    # Copied as a plain function it would take its first input as `self`.
    with pytest.raises(TypeError, match="not a function"):
        jit(Scaled().score)


def capped(txns: Columnar[Txn]) -> float:
    total = 0.0
    for j in range(len(txns.amount)):
        total += min(txns.amount[j], CAP)
    return total


@pytest.mark.parametrize("engine", ENGINES)
def test_a_record_and_a_frame_agree_after_a_global_was_edited_and_put_back(engine, monkeypatch):
    record = {"txns": [{"amount": 100.0}]}
    frame = pl.DataFrame({"txns": [record["txns"]] * 300})  # enough rows to be read straight out of Arrow
    old = flow(capped, name="p").compile(engine)
    old.run(record)
    with monkeypatch.context() as edit:
        edit.setattr(THIS, "CAP", 20.0)
        old_frame = old.run(frame)["capped"].unique().to_list()
        assert flow(capped, name="p").compile(engine).run(frame)["capped"].unique().to_list() == [20.0]
    if engine in ("stepped", "fused"):  # the other two read, or first compile, the step on that run
        assert old_frame == [10.0]
    new = flow(capped, name="p").compile(engine)
    assert new.run(record)["capped"] == 10.0
    assert new.run(frame)["capped"].unique().to_list() == [10.0]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
def test_a_step_run_in_python_reads_its_own_globals(engine):
    def module():
        namespace = {"CAP": 10.0}
        exec("def size(x: float) -> str:\n    return 'over' if x > CAP else 'under'\n", namespace)
        return namespace

    first, second = module(), module()
    flow(first["size"], name="p").compile(engine).run({"x": 15.0})
    exe = flow(second["size"], name="p").compile(engine)
    first["CAP"] = 20.0
    assert exe.run({"x": 15.0})["size"] == "over"


def cap_by_string(x: float) -> float:
    return x * getattr(config, "CAP")


def cap_or_default(x: float) -> float:
    return x * getattr(config, "CAP", 1.0)


def cap_if_any(x: float) -> float:
    return x * config.CAP if hasattr(config, "CAP") else x


def circumference(x: float) -> float:
    return x * getattr(np, "pi")


@pytest.mark.parametrize("engine", ENGINES)
def test_a_module_attribute_may_be_read_by_a_string(engine, monkeypatch):
    def run():
        steps = flow(cap_by_string, cap_or_default, cap_if_any, circumference, name="p")
        return list(steps.compile(engine).run({"x": 2.0}).values())[1:]

    assert run() == [20.0, 20.0, 20.0, 2.0 * np.pi]
    monkeypatch.setattr(config, "CAP", 30.0)
    assert run() == [60.0, 60.0, 60.0, 2.0 * np.pi]


@helper(signatures=[((float,), float)])
def same(x: float) -> float:
    return x


def swapped(f):
    compiled = njit(f)

    @functools.wraps(f)
    def inner(b, a):
        return compiled(a, b)

    return inner


def swapped_beside_a_helper(f):
    compiled = njit(f)

    @functools.wraps(f)
    def inner(b, a):
        return compiled(same(a), b)

    return inner


def renamed(f):
    compiled = njit(f)

    @functools.wraps(f)
    def inner(x, y):
        return compiled(x, y)

    return inner


def renamed_beside_a_helper(f):
    compiled = njit(f)

    @functools.wraps(f)
    def inner(x, y):
        return compiled(same(x), y)

    return inner


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("wrap", [swapped, swapped_beside_a_helper])
def test_a_wrapper_gets_its_inputs_by_name(engine, wrap):
    @wrap
    def less(a: float, b: float) -> float:
        return a - b

    exe = flow(less, name="p").compile(engine)
    assert exe.run({"a": 5.0, "b": 1.0})["less"] == 4.0
    assert exe.run(pl.DataFrame({"a": [5.0], "b": [1.0]}))["less"].to_list() == [4.0]


def as_helper(wrap):
    """`less` as a wrapped @helper, and a step that calls it by position."""
    @helper(signatures=[((float, float), float)])
    @wrap
    def less(a: float, b: float) -> float:
        return a - b

    # Without a file, so that no machine code comes from the disk cache of an earlier run.
    namespace = {"less": less}
    exec("def margin(a: float, b: float) -> float:\n    return less(a, b)\n", namespace)
    return less, namespace["margin"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("wrap, expected", [(swapped, -4.0), (swapped_beside_a_helper, -4.0),
                                            (renamed, 4.0), (renamed_beside_a_helper, 4.0)])
def test_a_wrapped_helper_gets_its_inputs_by_position(engine, wrap, expected):
    exe = flow(as_helper(wrap)[1], name="p").compile(engine)
    assert exe.run({"a": 5.0, "b": 1.0})["margin"] == expected
    assert exe.run(pl.DataFrame({"a": [5.0], "b": [1.0]}))["margin"].to_list() == [expected]
    assert not exe.fallbacks()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("wrap", [swapped, swapped_beside_a_helper])
@pytest.mark.parametrize("step_first", [True, False])
def test_one_wrapper_may_be_both_a_step_and_a_helper(engine, wrap, step_first):
    steps = as_helper(wrap)
    exe = flow(*(steps if step_first else steps[::-1]), name="p").compile(engine)
    out = exe.run({"a": 5.0, "b": 1.0})
    assert (out["less"], out["margin"]) == (4.0, -4.0)
    frame = exe.run(pl.DataFrame({"a": [5.0], "b": [1.0]}))
    assert frame.select("less", "margin").row(0) == (4.0, -4.0)


def _wrapping(declared):
    @functools.wraps(declared)
    def inner(b, a):
        return a - b

    return inner


def _with_a_signature(declared):
    def inner(b, a):
        return a - b

    inner.__name__, inner.__signature__ = declared.__name__, inspect.signature(declared)
    return inner


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("declare", [_wrapping, _with_a_signature, lambda f: njit(_wrapping(f))],
                         ids=["wraps", "signature", "njit"])
def test_wrappers_of_one_body_keep_the_argument_order_each_declares(engine, declare):
    def a_first(a: float, b: float) -> float: ...

    def b_first(b: float, a: float) -> float: ...

    out = flow(declare(a_first), declare(b_first), name="p").compile(engine).run({"a": 5.0, "b": 1.0})
    assert (out["a_first"], out["b_first"]) == (4.0, 4.0)


def test_the_disk_cache_files_code_under_the_values_it_was_compiled_with(tmp_path, monkeypatch):
    source = "CAP = 10.0\n\ndef capped_rate(x: float) -> float:\n    return x * CAP + 0.5\n"
    namespace: dict = {}
    exec(compile(source, "<cell>", "exec", dont_inherit=True), namespace)
    _, from_cell = jit(namespace["capped_rate"])
    (tmp_path / "capped_rate_module.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("capped_rate_module")
    try:
        assert jit(module.capped_rate)[1] is from_cell  # now cached on disk beside the module
        module.CAP = 20.0
        assert from_cell(1.0) == 10.5
        assert jit(module.capped_rate)[1](1.0) == 20.5
    finally:
        sys.modules.pop("capped_rate_module")
