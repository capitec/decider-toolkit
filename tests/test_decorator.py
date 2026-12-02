# Defining several overloads under one name is the point of decikit_function.
# ruff: noqa: F811

import pickle
from collections.abc import Sequence
from typing import Annotated, Literal, NewType, TypeVar, overload

import polars as pl
import pytest

from decikit._utils.function_dispatch import DispatchError, decikit_function
from decikit.pipeline._engine.params import param

# ----------------------------------------------------------------------------
# Module-level overloads, for tests that need importable or late-bound names
# ----------------------------------------------------------------------------


@decikit_function
def picklable(value: int) -> int:
    return value


@overload
def _renamed(value: int) -> int:
    return value


def _renamed(value): ...


renamed = decikit_function(_renamed, name="renamed")


class Frame:
    @decikit_function
    def combine(self, other: "Frame") -> str:
        return "frame"

    @decikit_function
    def combine(self, other: int) -> str:
        return "int"


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------


def test_dispatches_on_argument_type():
    @decikit_function
    def kind(value: int) -> str:
        return "int"

    @decikit_function
    def kind(value: str) -> str:
        return "str"

    assert kind(1) == "int"
    assert kind("a") == "str"


def test_no_matching_overload_lists_the_overloads():
    @decikit_function
    def kind(value: int) -> str:
        return "int"

    with pytest.raises(DispatchError, match=r"kind\(str\)") as error:
        kind("a")
    assert isinstance(error.value, TypeError)
    assert "kind(value: int) -> str" in str(error.value)


def test_defaults_and_keyword_arguments():
    @decikit_function
    def scale(value: int, factor: int = 2, *, offset: int = 0) -> int:
        return value * factor + offset

    @decikit_function
    def scale(value: str, factor: int = 2, *, offset: int = 0) -> str:
        return value * factor

    assert scale(3) == 6
    assert scale(3, 3) == 9
    assert scale(3, factor=3, offset=1) == 10
    assert scale(value=3) == 6
    assert scale("ab") == "abab"
    with pytest.raises(DispatchError):
        scale(3, factor="x")
    with pytest.raises(DispatchError):
        scale(3, unknown=1)


def test_positional_only_and_variadic_parameters():
    @decikit_function
    def total(first: int, /, *rest: int, **named: int) -> int:
        return first + sum(rest) + sum(named.values())

    @decikit_function
    def total(first: str, /, *rest: str) -> str:
        return first + "".join(rest)

    assert total(1, 2, 3, extra=4) == 10
    assert total("a", "b") == "ab"
    with pytest.raises(DispatchError):
        total(1, "b")
    with pytest.raises(DispatchError):
        total("a", extra="b")


def test_most_specific_overload_wins_regardless_of_order():
    @decikit_function
    def kind(value: object) -> str:
        return "object"

    @decikit_function
    def kind(value: int | None) -> str:
        return "int or None"

    @decikit_function
    def kind(value: int) -> str:
        return "int"

    @decikit_function
    def kind(value: bool) -> str:
        return "bool"

    @decikit_function
    def kind(value: Literal[0]) -> str:
        return "zero"

    assert kind(True) == "bool"
    assert kind(0) == "zero"
    assert kind(1) == "int"
    assert kind(None) == "int or None"
    assert kind("a") == "object"


def test_ambiguous_call_raises():
    @decikit_function
    def pair(left: int, right: object) -> str:
        return "left"

    @decikit_function
    def pair(left: object, right: int) -> str:
        return "right"

    assert pair(1, "a") == "left"
    with pytest.raises(DispatchError, match="Ambiguous"):
        pair(1, 2)


def test_same_name_in_different_modules_does_not_collide():
    def first(value: int) -> str:
        return "first"

    def second(value: int) -> str:
        return "second"

    first.__module__, second.__module__ = "module_a", "module_b"
    second.__qualname__ = first.__qualname__

    dispatch_first, dispatch_second = decikit_function(first), decikit_function(second)
    assert dispatch_first is not dispatch_second
    assert dispatch_first(1) == "first"
    assert dispatch_second(1) == "second"


def test_redefining_an_overload_replaces_it():
    @decikit_function
    def kind(value: int) -> str:
        return "old"

    @decikit_function
    def kind(value: int) -> str:
        return "new"

    assert kind(1) == "new"
    assert len(kind.overloads) == 1


def test_containers_are_checked_item_by_item():
    @decikit_function
    def kind(value: list[int]) -> str:
        return "list[int]"

    @decikit_function
    def kind(value: list[str]) -> str:
        return "list[str]"

    @decikit_function
    def kind(value: dict[str, dict[str, int | None]]) -> str:
        return "bins"

    @decikit_function
    def kind(value: tuple[int, ...]) -> str:
        return "tuple[int, ...]"

    @decikit_function
    def kind(value: tuple[int, str]) -> str:
        return "tuple[int, str]"

    assert kind([1, 2]) == "list[int]"
    assert kind(["a"]) == "list[str]"
    assert kind({"age": {"> 35": 30, "else": None}}) == "bins"
    assert kind((1, 2, 3)) == "tuple[int, ...]"
    assert kind((1, "a")) == "tuple[int, str]"
    with pytest.raises(DispatchError):
        kind({"age": {"> 35": "thirty"}})


def test_typevars_aliases_and_wrappers():
    Number = TypeVar("Number", int, float)
    Bounded = TypeVar("Bounded", bound=Sequence)
    UserId = NewType("UserId", int)
    type Text = str

    @decikit_function
    def kind(value: Number) -> str:
        return "number"

    @decikit_function
    def kind(value: Bounded) -> str:
        return "sequence"

    @decikit_function
    def kind(value: Annotated[Text, "metadata"]) -> str:
        return "text"

    @decikit_function
    def kind(value: UserId) -> str:
        return "user id"

    assert kind(1) == "user id"
    assert kind(1.5) == "number"
    assert kind([1]) == "sequence"
    assert kind("a") == "text"


def test_type_annotations():
    @decikit_function
    def kind(value: type[int]) -> str:
        return "int class"

    @decikit_function
    def kind(value: type) -> str:
        return "class"

    assert kind(bool) == "int class"
    assert kind(str) == "class"


def test_methods_and_forward_references():
    frame = Frame()
    assert frame.combine(Frame()) == "frame"
    assert frame.combine(1) == "int"


def test_unresolvable_annotation_names_the_overload():
    @decikit_function
    def broken(value: "Undefined") -> None:  # noqa: F821  # ty: ignore[unresolved-reference]
        pass

    with pytest.raises(NameError) as error:
        broken(1)
    assert "broken" in "".join(error.value.__notes__)


def test_overloads_can_delegate_to_each_other():
    @decikit_function
    def double(value: int) -> int:
        return value * 2

    @decikit_function
    def double(value: str) -> int:
        return double(int(value))

    assert double("21") == 42


def test_register_adds_an_overload_under_another_name():
    @decikit_function
    def kind(value: int) -> str:
        return "int"

    @kind.register
    def as_text(value: str) -> str:
        return "str"

    assert kind("a") == "str"
    assert as_text("a") == "str"


def test_keeps_the_metadata_of_the_first_overload():
    @decikit_function
    def documented(value: int) -> int:
        """Docs."""
        return value

    assert documented.__name__ == "documented"
    assert documented.__doc__ == "Docs."
    assert documented.__wrapped__(1) == 1


def test_pickles_by_reference():
    assert pickle.loads(pickle.dumps(picklable)) is picklable


def test_pickles_by_its_public_name():
    assert pickle.loads(pickle.dumps(renamed)) is renamed


def test_bind_makes_a_step_from_the_first_overload():
    @decikit_function
    def scaled(value: float, factor: int = param(2)) -> float:
        return value * factor

    @scaled.register
    def _scaled_expr(value: pl.Expr, factor: int = 2) -> pl.Expr:
        return value * factor

    step = scaled.bind(factor=10)
    frame = pl.DataFrame({"value": [1.0, 2.0]})

    assert step.name == "scaled"
    assert step.run(frame)["scaled"].to_list() == [10.0, 20.0]
    assert step.run(frame, params={"scaled": {"factor": 3}})["scaled"].to_list() == [3.0, 6.0]
    # Binding makes a step; direct calls keep dispatching with the old defaults.
    assert scaled(1.0) == 2.0
    assert frame.select(scaled(pl.col("value")))["value"].to_list() == [2.0, 4.0]


def test_dispatches_over_typing_overloads():
    @overload
    def _half(value: float) -> float:
        return value / 2

    @overload
    def _half(value: str) -> str:
        return value[: len(value) // 2]

    def _half(value):
        """Half of the value."""

    half = decikit_function(_half, name="half")

    assert half(3.0) == 1.5
    assert half("abcd") == "ab"
    assert half.__name__ == "half"
    assert half.__doc__ == "Half of the value."
    assert len(half.overloads) == 2


def test_bind_makes_a_step_from_the_first_typing_overload():
    @overload
    def _scaled(value: float, factor: int = param(2)) -> float:
        return value * factor

    @overload
    def _scaled(value: pl.Expr, factor: int = 2) -> pl.Expr:
        return value * factor

    def _scaled(value, factor=2):
        """Scaled by the factor."""

    scaled = decikit_function(_scaled, name="scaled")
    frame = pl.DataFrame({"value": [1.0, 2.0]})

    assert scaled.bind(factor=10).run(frame)["scaled"].to_list() == [10.0, 20.0]
