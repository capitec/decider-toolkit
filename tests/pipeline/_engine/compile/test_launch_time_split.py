"""A step returning what no kernel column stores falls back at build; a kernel numba refuses at launch is reported then.

Fused warns about both, stepped only lists them, interpreted reports nothing, and strict refuses both.
"""
import warnings
from typing import NewType, TypedDict

import numpy as np
import polars as pl
import pytest
from numba.core.errors import TypingError

from decikit.pipeline import param
from decikit.pipeline.steps import allow_fallback, flow
from decikit.pipeline._engine import Engine, FusedEngine, InterpretedEngine, SteppedEngine
from decikit.pipeline._engine.compile import Fallback, Kernel
from decikit.exceptions import EngineError, FallbackWarning
from decikit.lab.testing import assert_equivalent
from decikit.types import Text


class Offer(TypedDict):
    v: float


def offer(x: float) -> Offer:
    return {"v": x * 2}


def loose(x: float) -> dict:
    return {"v": x}


def offers(x: float) -> list[Offer]:
    return [{"v": x}, {"v": x + 1}]


@allow_fallback
def accepted(x: float) -> Offer:
    return {"v": x * 2}


def half(x: float) -> float:
    return x / 2


@allow_fallback
def halved(x: float) -> float:
    return x / 2


FRAME = pl.DataFrame({"x": [1.0, 4.0]})

Score = NewType("Score", float)


def as_numpy(x: float) -> np.float64:
    return x * 2


def as_score(x: float) -> Score:
    return x * 2


def as_either(x: float) -> int | float:
    return x * 2


def as_array(x: float) -> np.ndarray:
    return np.array([x, x])


def caught_fallbacks(run) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]


@pytest.mark.parametrize("fn, shown", [(offer, "Offer"), (loose, "dict"), (offers, "list[Offer]"),
                                       (as_array, "ndarray")])
def test_a_step_returning_a_container_falls_back_when_built_naming_its_output(fn, shown):
    exe = FusedEngine().bind(flow(fn, name="p"))
    caught = caught_fallbacks(exe.fallbacks)
    reason = exe.fallbacks()[f"p/{fn.__name__}"]
    assert reason.startswith(f"writes '{fn.__name__}' as {shown}, which no kernel stores; ")
    assert caught == [f"p/{fn.__name__} runs in Python, row by row: {reason}"]


def test_the_steps_beside_a_dict_step_stay_compiled_with_the_answers_of_interpreted():
    pipeline = flow(half, offer, name="p")
    with pytest.warns(FallbackWarning):
        out = assert_equivalent(pipeline, FRAME)
    assert out["half"].to_list() == [0.5, 2.0] and out["offer"].to_list() == [{"v": 2.0}, {"v": 8.0}]
    exe = FusedEngine().bind(pipeline)
    assert caught_fallbacks(lambda: (exe.run(FRAME), exe.run(FRAME), exe.run({"x": 1.0}))) == [
        f"p/offer runs in Python, row by row: {exe.fallbacks()['p/offer']}"]
    assert [type(exe.runner.units[c.id]) for c in exe.plan.calls] == [Kernel, Fallback]


def test_a_step_returning_an_array_answers_as_interpreted_rather_than_its_first_element():
    pipeline = flow(as_array, name="p")
    want = InterpretedEngine().bind(pipeline).run(FRAME)
    with pytest.warns(FallbackWarning):
        assert FusedEngine().bind(pipeline).run(FRAME).equals(want)


@pytest.mark.parametrize("fn", [as_numpy, as_score, as_either])
def test_a_step_writing_a_number_under_another_annotation_stays_in_the_shared_kernel(fn):
    exe = FusedEngine(strict_compile=True).bind(flow(half, fn, name="p"))
    assert exe.run(FRAME)[fn.__name__].to_list() == [2.0, 8.0]
    assert exe.fallbacks() == {}
    first, second = (exe.runner.units[c.id] for c in exe.plan.calls)
    assert isinstance(first, Kernel) and first is second


@pytest.mark.parametrize("mode", ["stepped", "fused"])
def test_strict_compile_refuses_a_dict_step_on_every_call(mode):
    exe = Engine.resolve(mode)(strict_compile=True).bind(flow(offer, name="p"))
    for _ in range(2):
        with pytest.raises(EngineError, match="p/offer runs in Python, row by row: writes 'offer' .*@allow_fallback"):
            exe.run(FRAME)


@pytest.mark.parametrize("mode", ["stepped", "fused"])
def test_allow_fallback_accepts_a_dict_step_silently_and_its_neighbour_stays_compiled(mode):
    exe = Engine.resolve(mode)(strict_compile=True).bind(flow(half, accepted, name="p"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert exe.run({"x": 1.0})["accepted"] == {"v": 2.0}
    assert exe.fallbacks()["p/accepted"].startswith("@allow_fallback: writes 'accepted' as Offer, which no kernel stores")


def test_stepped_lists_a_dict_step_without_a_warning():
    exe = SteppedEngine().bind(flow(offer, name="p"))
    assert caught_fallbacks(lambda: exe.run(FRAME)) == []
    assert set(exe.fallbacks()) == {"p/offer"}


def test_interpreted_reports_nothing():
    exe = InterpretedEngine(strict_compile=True).bind(flow(offer, name="p"))
    assert caught_fallbacks(lambda: exe.run(FRAME)) == []
    assert exe.fallbacks() == {}


def refused(*args):
    raise TypingError("a type the build did not see")


def split_after_the_build(exe):
    assert exe.fallbacks() == {}
    exe.runner.units[exe.plan.calls[0].id].fn = refused


@pytest.mark.parametrize("mode, warned", [("stepped", 0), ("fused", 1)])
def test_a_kernel_that_splits_at_launch_is_reported_once(mode, warned):
    exe = Engine.resolve(mode)().bind(flow(half, name="p"))
    split_after_the_build(exe)
    assert len(caught_fallbacks(lambda: (exe.run(FRAME), exe.run(FRAME)))) == warned
    assert exe.run(FRAME)["half"].to_list() == [0.5, 2.0]
    reason = exe.fallbacks()["p/half"]
    assert reason.startswith("split at launch: TypingError: ") and "a type the build did not see" in reason


@pytest.mark.parametrize("mode", ["stepped", "fused"])
def test_strict_compile_refuses_a_kernel_that_splits_at_launch_on_every_call(mode):
    exe = Engine.resolve(mode)(strict_compile=True).bind(flow(half, name="p"))
    split_after_the_build(exe)
    for _ in range(2):
        with pytest.raises(EngineError, match="p/half runs in Python, row by row: split at launch: TypingError"):
            exe.run(FRAME)
    assert exe.fallbacks() == {}


def test_allow_fallback_accepts_a_kernel_that_splits_at_launch_silently():
    exe = FusedEngine(strict_compile=True).bind(flow(halved, name="p"))
    split_after_the_build(exe)
    assert caught_fallbacks(lambda: exe.run(FRAME)) == []
    assert exe.fallbacks()["p/halved"].startswith("@allow_fallback: split at launch: TypingError: ")


def test_a_strict_refusal_is_the_top_level_strict_compile_error():
    import decikit
    from decikit.exceptions import StrictCompileError

    with pytest.raises(StrictCompileError, match="p/offer runs in Python, row by row"):
        FusedEngine(strict_compile=True).bind(flow(offer, name="p")).run(FRAME)
    assert issubclass(StrictCompileError, EngineError)
    assert "StrictCompileError" in decikit.__all__ and "StrictCompileError" in decikit.exceptions.__all__


def is_named(employer: Text, name: str = param("GOV"), table: dict = param({"k": 1.0})) -> bool:
    return employer == name and len(employer) == 3


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("mode", ["interpreted", "stepped", "fused"])
def test_a_step_split_at_launch_reads_text_and_str_params_as_a_python_step_does(mode):
    exe = Engine.resolve(mode)().bind(flow(is_named, half, name="p"))
    for _ in range(2):
        assert exe.run(pl.DataFrame({"employer": ["GOV", "private"], "x": [1.0, 4.0]}))["is_named"].to_list() == [
            True, False]
        assert exe.run({"employer": "GOV", "x": 1.0})["is_named"] is True
    if mode != "interpreted":
        assert exe.fallbacks()["p/is_named"].startswith("split at launch: ")
