# Overloads under one name are the point of decikit_function.
# ruff: noqa: F811
import threading
from dataclasses import dataclass, replace
from typing import NamedTuple

import polars as pl
import pytest

from decikit._utils.function_dispatch import CompileProperties, Dispatcher, decikit_function
from decikit.analytics._managers import BoundFunction
from decikit.analytics.scoring import points
from decikit.analytics.scoring import PointsStep
from decikit.pipeline._engine.params import input, missing_as, param
from decikit.pipeline.ir import to_ir
from decikit.pipeline.steps._function import FunctionStep, step
from decikit.types.bins import Bin, FeatureBins, Scorecard


@dataclass(frozen=True, slots=True, eq=False)
class Renamed(FunctionStep):
    """A step type with its own `bind`: the first overload, writing `output`."""

    @classmethod
    def bind(cls, function: Dispatcher, /, *, output: str) -> "Renamed":
        return cls(function.overloads[0], (output,), name=output)


def test_a_bare_decorator_binds_to_a_function_step():
    @decikit_function
    def scaled(value: float, factor: int = param(2)) -> float:
        return value * factor

    s = scaled.bind(factor=3)

    assert isinstance(scaled, Dispatcher)
    assert type(s) is FunctionStep
    assert s.parameters()["scaled"]["factor"]["default"] == 3


def test_options_without_a_function_return_a_decorator():
    @decikit_function(name="renamed")
    def original(value: int) -> int:
        return value

    assert isinstance(original, Dispatcher)
    assert original.__name__ == "renamed"


def test_bind_calls_the_named_steps_own_bind():
    @decikit_function(bind=Renamed.bind)
    def double(value: float) -> float:
        return value * 2

    @decikit_function
    def double(value: str) -> str:   # joins, keeping Renamed.bind
        return value * 2

    s = double.bind(output="twice")

    assert double("ab") == "abab"
    assert type(s) is Renamed
    assert s.run(pl.DataFrame({"value": [1.0, 2.5]}))["twice"].to_list() == [2.0, 5.0]


def test_an_overload_cannot_change_bind():
    @decikit_function
    def kind(value: int) -> str:
        return "int"

    with pytest.raises(TypeError, match="binds with FunctionStep.bind"):
        @decikit_function(bind=Renamed.bind)
        def kind(value: str) -> str:
            return "str"


@pytest.mark.parametrize("bind", [lambda function: None, PointsStep.from_bins, PointsStep])
def test_bind_takes_only_a_bindable_steps_bind(bind):
    with pytest.raises(TypeError, match="Bindable step's bind"):
        @decikit_function(bind=bind)
        def fn(value: int) -> int:
            return value


def test_with_defaults_is_the_copy_with_new_param_defaults():
    @decikit_function
    def scaled(value: float, factor: int = param(2)) -> float:
        return value * factor

    s = scaled.bind().with_defaults(factor=5)

    assert s.run(pl.DataFrame({"value": [1.0]}))["scaled"].to_list() == [5.0]


def test_bound_function_wires_inputs():
    @decikit_function(bind=BoundFunction.bind)
    def margin(price: float, cost: float) -> float:
        return price - cost

    s = margin.bind(price=input("list_price", missing=0.0))
    out = s.run(pl.DataFrame({"list_price": [10.0, None], "cost": [4.0, 1.0]}))

    assert type(s) is BoundFunction
    assert out["margin"].to_list() == [6.0, -1.0]


def test_bound_function_reads_a_missing_as_argument_from_its_column():
    @decikit_function(bind=BoundFunction.bind)
    def net(price: float, discount: float = missing_as(0.0)) -> float:
        return price - discount

    out = net.bind().run(pl.DataFrame({"price": [10.0, 10.0], "discount": [3.0, None]}))

    assert out["net"].to_list() == [7.0, 10.0]


def test_points_binds_to_a_points_step():
    age = _age_card()

    card = points.bind(scorecard=age)

    assert type(card) is PointsStep
    assert card.run(pl.DataFrame({"age": [20.0, 31.0]}))["score"].to_list() == [points(age, {"age": 20.0}),
                                                                                points(age, {"age": 31.0})]


def _age_card() -> Scorecard:
    return Scorecard.of(age=FeatureBins(bins=[Bin(upper_bound=25, woe=-0.4, points=5), Bin(lower_bound=25, woe=0.3, points=10)]))


def _margin(price: float, cost: float) -> float:
    return price - cost


margin = decikit_function(_margin, name="margin", bind=BoundFunction.bind)


@pytest.mark.parametrize("make", [
    lambda *name: margin.bind(*name),
    lambda *name: points.bind(*name, scorecard=_age_card()),
], ids=["bound_function", "scorecard"])
def test_bind_names_the_step_positionally(make):
    s = make("placed")

    assert (s.name, to_ir(s).origin.path) == ("placed", "placed")


def test_the_decorators_compile_properties_reach_every_step():
    props = CompileProperties(nogil=True, suppress_checks=("int64_overflow",))

    @decikit_function(compile=props)
    def ratio(a: float, b: float) -> float:
        return a / b

    s = ratio.bind()

    assert (s.nogil, list(s.suppress_checks)) == (True, ["int64_overflow"])
    assert to_ir(s).origin.suppress_checks == ("int64_overflow",)
    assert replace(ratio.bind(), nogil=False).nogil is False


def test_a_function_argument_may_be_called_name():
    @decikit_function
    def label(name: float, factor: int = param(2)) -> float:
        return name * factor

    s = label.bind("doubled_name", name=input("amount"), factor=3)

    assert s.name == "doubled_name"
    assert s.run(pl.DataFrame({"amount": [2.0]}))["label"].to_list() == [6.0]


def test_bind_wires_an_input_to_another_column_and_fills_nulls():
    @decikit_function
    def scaled(value: float, factor: int = param(2)) -> float:
        return value * factor

    s = scaled.bind(value=input("amount", missing=1.0), factor=param(3, ge=0))

    assert s.run(pl.DataFrame({"amount": [2.0, None]}))["scaled"].to_list() == [6.0, 3.0]
    assert scaled.bind(factor=3)(2.0) == 6.0
    assert s.parameters().defaults() == {"scaled": {"factor": 3}}


def test_bind_says_which_arguments_take_which_wiring():
    @decikit_function
    def scaled(value: float, factor: int = param(2)) -> float:
        return value * factor

    with pytest.raises(ValueError, match=r"unknown argument\(s\) \['id'\]"):
        scaled.bind(id="0123abcdef45")
    with pytest.raises(TypeError, match="'value' is an input"):
        scaled.bind(value=3.0)
    with pytest.raises(TypeError, match="'factor' is a param"):
        scaled.bind(factor=input("x"))


def test_output_follows_a_relabel_and_wires_the_next_step():
    @decikit_function
    def double(x: float) -> float:
        return x * 2

    @decikit_function
    def inc(y: float) -> float:
        return y + 1

    first = double.bind().relabel(writes={"double": "twice"})
    second = inc.bind(y=input(first.output, missing=0.0))

    assert (first.output, first.outputs) == ("twice", ("twice",))
    assert (first | second).run(pl.DataFrame({"x": [1.0, 4.0]}))["inc"].to_list() == [3.0, 9.0]


class Band(NamedTuple):
    low: float
    high: float


@decikit_function
def band(x: float, width: float = param(1.0)) -> Band:
    return Band(x - width, x + width)


def test_a_named_tuple_return_names_the_outputs_and_each_field_wires_on():
    @decikit_function
    def span(hi: float, lo: float) -> float:
        return hi - lo

    b = band.bind()
    wired = span.bind(hi=input(b.output.high), lo=input(b.output.low))
    out = (b | wired).run(pl.DataFrame({"x": [5.0]}), params={"band": {"width": 2.0}})

    assert b.outputs == ("low", "high")
    assert out["span"].to_list() == [4.0]
    renamed = b.relabel(writes={"low": "floor"})
    assert renamed.output == Band("floor", "high")


def test_several_unnamed_outputs_have_no_single_output():
    @decikit_function
    def pair(x: float) -> tuple[float, float]:
        return x, x

    s = step(pair.overloads[0], outputs=("a", "b"))
    with pytest.raises(TypeError, match=r"use \.outputs"):
        s.output
    assert s.outputs == ("a", "b")


def test_a_step_binds_to_its_own_arguments():
    @decikit_function
    def scaled(value: float, factor: int = param(2)) -> float:
        return value * factor

    s = scaled.bind("triple", factor=3)
    card = points.bind("card", scorecard=_age_card(), output_name="points")

    assert (s.name, s.outputs) == ("triple", ("scaled",))
    assert s.run(pl.DataFrame({"value": [1.0]}))["scaled"].to_list() == [3.0]
    assert (card.name, card.output_name) == ("card", "points")
    assert "points" in card.run(pl.DataFrame({"age": [31.0]})).columns


def test_a_concurrent_first_call_sees_every_overload():
    # Resolving compares overload keys; the metaclass runs a call from another thread in the middle of it.
    hook = []

    class Meta(type):
        def __eq__(cls, other):
            while hook:
                hook.pop()()
            return type.__eq__(cls, other)

        __hash__ = type.__hash__

    class A(metaclass=Meta): ...

    class B(metaclass=Meta): ...

    @decikit_function
    def pick(x: A) -> str:
        return "A"

    @decikit_function
    def pick(x: B) -> str:
        return "B"

    seen = []

    def other_thread():
        try:
            seen.append(pick(B()))
        except Exception as e:  # noqa: BLE001
            seen.append(e)

    thread = threading.Thread(target=other_thread)

    def call_from_other_thread():
        # Once the overloads are published the call waits for the lock, so don't wait for it here.
        thread.start()
        thread.join(timeout=0.5)

    hook.append(call_from_other_thread)
    assert pick(B()) == "B"
    thread.join(timeout=5)
    assert seen == ["B"]
