"""One param name written in several fields of a step: one param when the refs agree, else an error at build."""
from __future__ import annotations

import polars as pl
import pytest

from decikit.exceptions import IRError, ParamsError, WiringError
from decikit.pipeline.ir import CallNode, Output, ParamDecl
from decikit.pipeline._engine import to_ir
from decikit.pipeline._engine.params import param
from decikit.pipeline.steps import ConfigurableStep, CustomFunction, Value, each, flow

ENGINES = ("interpreted", "stepped", "fused", "polars")
DF = pl.DataFrame({"x": [-9.0, 1.0, 9.0]})
LEVEL = {"param": "level", "default": 2.0}


class Band(CustomFunction):
    x: str
    low: Value[float]
    high: Value[float]

    @staticmethod
    def impl(x: float, low: float, high: float) -> float:
        return min(max(x, -low), high * 10.0)


def band(low, high):
    return Band(name="b", x="x", low=low, high=high)


@pytest.mark.parametrize("engine", ENGINES)
def test_one_ref_feeds_two_arguments_and_is_one_param(engine):
    step = band(LEVEL, LEVEL)
    assert step.parameters() == {"b": {"level": {"type": "float", "default": 2.0}}}
    exe = step.compile(engine)
    assert exe.run(DF)["b"].to_list() == [-2.0, 1.0, 9.0]
    assert exe.run(DF, params={"b": {"level": 0.5}})["b"].to_list() == [-0.5, 1.0, 5.0]
    assert exe.run({"x": -9.0}, params={"b": {"level": 0.5}})["b"] == -0.5


@pytest.mark.parametrize("engine", ENGINES)
def test_one_shared_ref_feeds_two_arguments(engine):
    ref = {**LEVEL, "shared": True}
    out = band(ref, ref).run(DF, params={"shared": {"level": 0.5}}, engine=engine)
    assert out["b"].to_list() == [-0.5, 1.0, 5.0]
    assert band(ref, ref).parameters()["shared"]["level"]["used_by"] == ["b"]


@pytest.mark.parametrize("engine", ENGINES)
def test_one_text_param_feeds_two_arguments(engine):
    class Same(CustomFunction):
        x: str
        a: Value[str]
        b: Value[str]

        @staticmethod
        def impl(x: str, a: str, b: str) -> bool:
            return x == a and x == b

    ref = {"param": "word", "default": "yes"}
    exe = Same(name="s", x="x", a=ref, b=ref).compile(engine)
    frame = pl.DataFrame({"x": ["yes", "no"]})
    assert exe.run(frame)["s"].to_list() == [True, False]
    assert exe.run(frame, params={"s": {"word": "no"}})["s"].to_list() == [False, True]


def test_one_ref_feeds_two_arguments_inside_each():
    frame = pl.DataFrame({"items": [[{"x": -9.0}, {"x": 9.0}]]})
    pipeline = flow(each("items", flow(band(LEVEL, LEVEL), name="item"), name="rows"), name="f")
    out = pipeline.run(frame, params={"f": {"rows": {"level": 0.5}}})
    assert [i["b"] for i in out["items"][0]] == [-0.5, 5.0]


@pytest.mark.parametrize("low, high", [(LEVEL, {"param": "level"}), ({"param": "level"}, LEVEL)])
def test_a_default_given_by_one_ref_is_the_params_default(low, high):
    assert band(low, high).parameters() == {"b": {"level": {"type": "float", "default": 2.0}}}
    assert band(low, high).run(DF)["b"].to_list() == [-2.0, 1.0, 9.0]


def test_two_refs_without_a_default_are_one_required_param():
    step = band({"param": "level"}, {"param": "level"})
    with pytest.raises(ParamsError, match="param 'level' is required"):
        step.run(DF)
    assert step.run(DF, params={"b": {"level": 0.5}})["b"].to_list() == [-0.5, 1.0, 5.0]


def test_equal_defaults_agree_however_they_are_written():
    assert band({"param": "level", "default": 2}, LEVEL).run(DF)["b"].to_list() == [-2.0, 1.0, 9.0]
    nan = {"param": "level", "default": float("nan")}
    assert set(band(nan, {**nan, "default": float("nan")}).parameters()["b"]) == {"level"}


def test_two_defaults_for_one_param_are_refused():
    with pytest.raises(WiringError, match="b: param 'level' has two defaults, 2.0 and 5.0"):
        to_ir(band(LEVEL, {"param": "level", "default": 5.0}))


def test_a_local_and_a_shared_param_of_one_name_are_refused():
    with pytest.raises(WiringError, match="b: param 'level' is read from the step's own params and from shared.level"):
        to_ir(band(LEVEL, {**LEVEL, "shared": True}))


def test_one_param_used_as_two_types_is_refused():
    class Repeat(CustomFunction):
        x: str
        scale: Value[float]
        times: Value[int]

        @staticmethod
        def impl(x: float, scale: float, times: int) -> float:
            return x * scale * times

    with pytest.raises(WiringError, match="r: param 'k' is used as float and as int"):
        to_ir(Repeat(name="r", x="x", scale={"param": "k", "default": 2}, times={"param": "k", "default": 2}))


def test_a_ref_named_like_a_param_of_the_function_is_refused():
    def capped(x: float, low: float, cap: float = param(2.0, le=5.0)) -> float:
        return min(max(x, low), cap)

    class Capped(ConfigurableStep):
        low: Value[float]

        def to_ir(self, ctx):
            return ctx.call(self, capped, values={"low": self.low})

    with pytest.raises(WiringError, match="c: param 'cap' has two defaults, 2.0 and 1.0"):
        to_ir(Capped(name="c", low={"param": "cap", "default": 1.0}))
    with pytest.raises(WiringError, match="c: param 'cap' is declared twice with different bounds"):
        to_ir(Capped(name="c", low={"param": "cap", "default": 2.0}))
    assert Capped(name="c", low={"param": "low", "default": 1.0}).run(DF)["c"].to_list() == [1.0, 1.0, 2.0]


def test_a_row_function_is_refused_a_param_declared_twice():
    class Row(ConfigurableStep):
        def to_ir(self, ctx):
            decl = ParamDecl("k", float, 1.0)
            return CallNode(ctx.origin(self), "row", lambda row, params, consts: params, (), (Output("a", float),),
                            (decl, decl))

    with pytest.raises(IRError, match=r"r: a row function reads its params by position.*\['k', 'k'\]"):
        to_ir(Row(name="r"))
