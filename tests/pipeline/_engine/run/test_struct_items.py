"""A struct written as one `Item` and returned or read as another is taken by field name, never by position."""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.exceptions import NotIntegralError
from decikit.pipeline import branch, flow, missing_as, param_table, step
from decikit.pipeline._engine.boundary.errors import ArrowKindError
from decikit.pipeline.steps import optimise
from decikit.types import Struct

ENGINES = ("interpreted", "stepped", "fused", "polars")

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")


class Applicant(TypedDict):
    income: float
    age: int


class SameFields(TypedDict):
    income: float
    age: int


class AgeFirst(TypedDict):
    age: int
    income: float


class FloatAge(TypedDict):
    income: float
    age: float


class Indebted(TypedDict):
    income: float
    age: int
    debt: float


class Span(TypedDict):
    lo: float
    hi: float


class HighFirst(TypedDict):
    hi: float
    lo: float


def reordered(a: Struct[Applicant]) -> Struct[AgeFirst]:
    return a


def widened(a: Struct[Applicant]) -> Struct[FloatAge]:
    return a


def narrowed(a: Struct[Indebted]) -> Struct[Applicant]:
    return a


def by_table(a: Struct[Applicant], t=param_table({"band": int}, default=[{"band": 1}])) -> Struct[AgeFirst]:
    return a


def answers(pipeline, engine, record, name):
    exe = pipeline.compile(engine)
    return exe.run(record)[name], exe.run(pl.DataFrame([record, record]))[name].to_list()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fn", (reordered, widened, narrowed, by_table))
def test_a_struct_returned_as_another_item_keeps_each_field_under_its_name(fn, engine):
    record = {"a": {"income": 1500.0, "age": 42, "debt": 9.0}}
    one, rows = answers(flow(fn, name="p"), engine, record, fn.__name__)
    assert (one["income"], one["age"]) == (1500.0, 42)
    assert rows == [{"income": 1500.0, "age": 42}] * 2


def refused(exe, record, error, match):
    for data in (record, pl.DataFrame([record]), pl.DataFrame([record, record])):
        with pytest.raises(error, match=match):
            exe.run(data)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fn", (reordered, widened, narrowed, by_table))
@pytest.mark.parametrize("age", (42.9, float("nan")))
def test_a_struct_handed_on_as_another_item_must_still_hold_a_whole_int(fn, engine, age):
    def years_left(handed: Struct[FloatAge]) -> float:
        return 65.0 - handed["age"]

    record = {"income": 1.0, "age": age, "debt": 9.0}
    for pipeline in (flow(fn, name="p"), flow(step(fn, output="handed"), years_left, name="p")):
        exe = pipeline.compile(engine)
        # Twice: a kernel that splits does so at its first launch, and its steps run in Python from then on.
        refused(exe, {"a": record}, NotIntegralError, "input 'a.age'.* is declared int but got")
        exe.run({"a": record | {"age": 42}})
        refused(exe, {"a": record}, NotIntegralError, "input 'a.age'.* is declared int but got")


@pytest.mark.parametrize("engine", ENGINES)
def test_a_struct_field_of_text_is_refused_by_a_python_step_reading_a_number(engine):
    def shown(a: Struct[Applicant]) -> str:
        return str(a["age"])

    for fn in (widened, shown):
        refused(flow(fn, name="p").compile(engine), {"a": {"income": 1.0, "age": "7"}}, ArrowKindError, "'?a.age'?")


def positive(x: float) -> bool:
    return x > 0.0


def aged(x: float) -> Struct[FloatAge]:
    return x, x * 10.0


def aged_dict(x: float) -> Struct[FloatAge]:
    return {"income": x, "age": x * 10.0}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("make", (aged, aged_dict))
def test_a_python_step_refuses_a_fraction_another_step_wrote_in_a_field_it_reads_as_an_int(make, engine):
    def shown(made: Struct[Applicant]) -> str:
        return str(made["age"] / 2)

    def filled(made: Struct[Applicant] = missing_as({"income": 0.0, "age": 6})) -> float:
        return made["age"] / 2

    def unwritten(x: float) -> float:
        return x

    @step(output="shown")
    def unread(x: float) -> str:
        return "unread"

    writer = step(make, output="made")
    some = branch(positive, writer, unwritten, modifies=["made"], name="b")
    armed = branch(positive, shown, unread, modifies=["shown"], name="b")
    for pipeline, name, halves in ((flow(writer, shown, name="p"), "shown", ["21.0", "-10.0"]),
                                   (flow(writer, armed, name="p"), "shown", ["21.0", "unread"]),
                                   (flow(some, filled, name="p"), "filled", [21.0, 3.0])):
        exe = pipeline.compile(engine)
        assert exe.run(pl.DataFrame({"x": [4.2, -2.0]}))[name].to_list() == halves
        assert [exe.run({"x": x})[name] for x in (4.2, -2.0)] == halves
        refused(exe, {"x": 4.25}, NotIntegralError, "input 'made.age'.* is declared int but got 42.5")
        # The polars engine runs a frame in batches, so it cannot number the row.
        with pytest.raises(NotIntegralError, match="made.age" if engine == "polars" else r"'made.age' \(row 2\)"):
            exe.run(pl.DataFrame({"x": [4.2, -2.0, 4.25]}))


def spanned(x: float) -> Struct[Span]:
    return x, x + 1.0


def spanned_dict(x: float) -> Struct[Span]:
    return {"lo": x, "hi": x + 1.0}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("make", (spanned, spanned_dict))
def test_a_struct_a_step_wrote_is_read_and_returned_by_name_as_another_item(make, engine):
    @step(output="out")
    def flipped(made: Struct[Span]) -> Struct[HighFirst]:
        return made

    @step(output="out")
    def read_flipped(made: Struct[HighFirst]) -> Struct[HighFirst]:
        return made

    for reader in (flipped, read_flipped):
        pipeline = flow(step(make, output="made"), reader, name="p")
        assert answers(pipeline, engine, {"x": 1.0}, "out") == ({"lo": 1.0, "hi": 2.0}, [{"lo": 1.0, "hi": 2.0}] * 2)


@pytest.mark.parametrize("engine", ENGINES)
def test_steps_reading_one_struct_as_two_items_each_get_their_own(engine):
    def width(spanned: Struct[Span]) -> float:
        return spanned["hi"] - spanned["lo"]

    def flipped(spanned: Struct[HighFirst]) -> Struct[HighFirst]:
        return spanned

    pipeline = flow(spanned, width, flipped, name="p")
    assert answers(pipeline, engine, {"x": 1.0}, "width") == (1.0, [1.0, 1.0])
    assert answers(pipeline, engine, {"x": 1.0}, "flipped") == ({"lo": 1.0, "hi": 2.0}, [{"lo": 1.0, "hi": 2.0}] * 2)

    def aged(x: float) -> Struct[FloatAge]:
        return x, x

    def whole(aged: Struct[Applicant]) -> int:
        return aged["age"]

    def squared(aged: Struct[FloatAge]) -> float:
        return aged["age"] * aged["age"]   # past int64, so an int read here would wrap

    pipeline = flow(aged, whole, squared, name="p")
    assert answers(pipeline, engine, {"x": 2.0**40}, "squared") == (2.0**80, [2.0**80] * 2)


def in_an_arm(make, reader, other):
    arm = flow(step(make, output="made"), reader, name="arm")
    return flow(branch(positive, arm, other, modifies=["out"], name="b"), name="p")


@pytest.mark.parametrize("engine", ENGINES)
def test_a_struct_made_in_an_arm_is_returned_there_by_name_as_another_item(engine):
    @step(output="out")
    def handed_on(made: Struct[HighFirst]) -> Struct[HighFirst]:
        return made

    @step(output="out")
    def zero(x: float) -> Struct[HighFirst]:
        return 0.0, 0.0

    pipeline = in_an_arm(spanned, handed_on, zero)
    assert answers(pipeline, engine, {"x": 1.0}, "out") == ({"lo": 1.0, "hi": 2.0}, [{"lo": 1.0, "hi": 2.0}] * 2)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_fraction_made_in_an_arm_is_refused_by_a_reader_whose_item_has_an_int(engine):
    @step(output="out")
    def half_age(made: Struct[Applicant]) -> float:
        return made["age"] / 2

    @step(output="out")
    def no_age(x: float) -> float:
        return 0.0

    pipeline = in_an_arm(aged, half_age, no_age)
    assert answers(pipeline, engine, {"x": 4.2}, "out") == (21.0, [21.0, 21.0])
    with pytest.raises(NotIntegralError, match="made.age.* is declared int but got 42.5"):
        pipeline.compile(engine).run({"x": 4.25})


@pytest.mark.parametrize("engine", ENGINES)
def test_optimise_keeps_a_winning_record_written_as_another_item(engine):
    @step(output="count")
    def three() -> int:
        return 3

    @step(output="score")
    def score(index: int) -> float:
        return float(index)

    @step(output="record")
    def candidate(index: int, x: float) -> Struct[HighFirst]:
        return x + index, x

    best = optimise(three, flow(score, candidate, name="evaluate"), max_candidates=3, name="best", record=Span)
    assert answers(flow(best, name="p"), engine, {"x": 1.0}, "record") == ({"lo": 1.0, "hi": 4.0},
                                                                          [{"lo": 1.0, "hi": 4.0}] * 2)


HIGH_FIRST = np.array([(9.0, 1.0)], dtype=[("hi", "f8"), ("lo", "f8")])
IN_ORDER = np.array([(1.0, 9.0)], dtype=[("lo", "f8"), ("hi", "f8")])
UNNAMED = np.array([(1.0, 9.0)], dtype="f8,f8")


@pytest.mark.parametrize("engine", ENGINES)
def test_a_row_of_a_structured_array_is_returned_by_its_own_field_names(engine):
    def high_first(x: float) -> Struct[Span]:
        return HIGH_FIRST[0]

    def in_order(x: float) -> Struct[Span]:
        return IN_ORDER[0]

    def unnamed(x: float) -> Struct[Span]:
        return UNNAMED[0]

    for fn in (high_first, in_order):
        assert answers(flow(fn, name="p"), engine, {"x": 1.0}, fn.__name__) == ({"lo": 1.0, "hi": 9.0},
                                                                               [{"lo": 1.0, "hi": 9.0}] * 2)
    with pytest.raises(ValueError, match="field lo: Field required"):
        flow(unnamed, name="p").compile(engine).run({"x": 1.0})


@pytest.mark.parametrize("engine", ("stepped", "fused"))
def test_a_struct_returned_as_an_item_of_the_same_fields_still_compiles(engine):
    def same(a: Struct[Applicant]) -> Struct[SameFields]:
        return a

    def in_order(x: float) -> Struct[Span]:
        return IN_ORDER[0]

    assert flow(same, in_order, name="p").compile(engine).fallbacks() == {}
    [reason] = flow(reordered, name="p").compile(engine).fallbacks().values()
    assert "returning a record of other fields" in reason and "return a tuple of the fields" in reason
