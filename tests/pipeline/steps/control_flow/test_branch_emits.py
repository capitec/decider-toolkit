"""Emits inside a branch arm or an `each` item: a row outputs the value of the arm it took, an item keeps its own."""
import datetime as dt

import polars as pl
import pytest

from decikit.exceptions import WiringError
from decikit.lab.testing import assert_equivalent
from decikit.pipeline._engine.wiring import resolve
from decikit.pipeline.steps import allow_fallback, branch, each, flow, loop, step
from decikit.pipeline.steps.scorecard import PointsStep


def card(name: str, points: float, variables=("age",)) -> PointsStep:
    return PointsStep.load({"type": "scorecard", "name": name, "variables": [
        {"type": "scored", "variable_name": v, "default": {"value": 0},
         "bins": [{"value": points, "upper_bound": 30}, {"value": 2 * points, "lower_bound": 30}]}
        for v in variables]})


def thin_file(months_on_book: int) -> bool:
    return months_on_book < 12


def segment(months_on_book: int) -> int:
    return 0 if months_on_book < 12 else 1 if months_on_book < 36 else 2


def test_segment_scorecards_output_each_rows_own_reason_codes():
    segmented = flow(branch(thin_file, card("thin", 5), card("thick", 50), modifies=["score"], name="segment"),
                     name="credit")
    out = assert_equivalent(segmented, pl.DataFrame({"months_on_book": [3, 60], "age": [25, 25]}))
    assert out["age_score"].to_list() == out["score"].to_list() == [5.0, 50.0]


def test_a_name_only_some_arms_emit_is_null_on_the_other_arms_rows():
    cards = card("young", 1, ["age"]), card("mid", 10, ["age", "income"]), card("old", 100, ["income"])
    segmented = flow(branch(segment, *cards, modifies=["score"], name="segment"), name="credit")
    frame = pl.DataFrame({"months_on_book": [3, 20, 60], "age": [25, 25, 25], "income": [40, 40, 40]})
    out = assert_equivalent(segmented, frame)
    assert out["age_score"].to_list() == [1.0, 10.0, None]
    assert out["income_score"].to_list() == [None, 20.0, 200.0]
    assert out["score"].to_list() == [1.0, 30.0, 200.0]


def test_emits_inside_an_each_item_stay_item_fields():
    items = pl.DataFrame({"applicants": [[{"age": 25}, {"age": 40}]]},
                         schema={"applicants": pl.List(pl.Struct({"age": pl.Int64}))})
    household = flow(each("applicants", flow(card("thin", 5), name="item"), name="applicants"), name="household")
    out = assert_equivalent(household, items)
    assert out.columns == ["applicants"]
    assert [item["age_score"] for item in out["applicants"][0]] == [5.0, 10.0]


def test_arms_emitting_one_name_at_different_types_is_an_error():
    @step(output="reason")
    def as_text(x: float) -> str:
        return "low"

    @step(output="reason")
    def as_code(x: float) -> int:
        return 1

    @step(output="y")
    def y(x: float) -> float:
        return x

    arms = flow(as_text, y, name="a").emit("reason"), flow(as_code, y, name="b").emit("reason")
    with pytest.raises(WiringError, match="arms disagree on the type of 'reason'"):
        resolve(flow(branch(thin_file, *arms, modifies=["y"], name="br"), name="p"))


@step(output="pts")
def plus_100(x: float) -> float:
    return x + 100


@step(output="pts")
@allow_fallback
def plus_100_in_python(x: float) -> float:
    return float(str(x + 100))


@step(output="pts")
def plus_1000(x: float) -> float:
    return x + 1000


@step(output="score")
def double(x: float) -> float:
    return x * 2


@step(output="n")
def start(x: float) -> int:
    return 0


@step(output="n")
def count(n: int) -> int:
    return n + 1


def big(x: float) -> bool:
    return x > 15


def small(x: float) -> bool:
    return x < 10


def again(n: int, x: float) -> bool:
    return n < 1 and x < 10


@pytest.mark.parametrize("inner", ["branch", "loop"])
@pytest.mark.parametrize("first", [plus_100, plus_100_in_python])
def test_an_arm_emitting_from_a_nested_branch_or_loop_is_null_on_rows_it_skips(inner, first):
    nested = {
        "branch": branch(small, flow(plus_1000, double, name="ia").emit("pts"), flow(double, name="ib"),
                         modifies=["score"], name="inner"),
        "loop": loop(again, flow(count, plus_1000, name="body").emit("pts"), carries=["n"], max_iterations=3,
                     name="inner"),
    }[inner]
    arms = flow(first, double, name="a").emit("pts"), flow(nested, double, name="mid")
    pipeline = flow(start, branch(big, *arms, modifies=["score"], name="br"), name="p")
    out = assert_equivalent(pipeline, pl.DataFrame({"x": [5.0, 15.0, 25.0]}))
    assert out["pts"].to_list() == [1005.0, None, 125.0]


@step(output="pts")
def minus_one(x: float) -> float:
    return -1.0


@pytest.mark.parametrize("emitted_again", [False, True])
def test_an_arm_re_emitting_a_value_from_before_the_branch_gives_it_on_that_arms_rows(emitted_again):
    keeps, rewrites = flow(double, name="a").emit("pts"), flow(plus_100, double, name="b").emit("pts")
    pipeline = flow(minus_one, branch(big, keeps, rewrites, modifies=["score"], name="br"), name="p")
    out = assert_equivalent(pipeline.emit("pts") if emitted_again else pipeline,
                            pl.DataFrame({"x": [5.0, 15.0, 25.0]}))
    assert out["pts"].to_list() == [105.0, 115.0, -1.0]


@pytest.mark.parametrize("annotation, came, computed", [
    (float, [7.5, 8.5], 2.25), (int, [7, 8], 2), (bool, [False, True], True), (str, ["a", "b"], "w"),
    (dt.date, [dt.date(2026, 1, 1), dt.date(2026, 1, 2)], dt.date(2026, 2, 1))], ids=str)
@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.filterwarnings("error:assert_equivalent skipped")
def test_an_input_column_one_arm_emits_beside_a_computed_value_is_right_on_every_engine(annotation, came, computed, swapped):
    @step(output="v")
    @allow_fallback
    def compute(x: float) -> annotation:
        return computed

    arms = flow(double, name="keeps").emit("v"), flow(compute, double, name="writes").emit("v")
    pipeline = flow(branch(big, *(arms[::-1] if swapped else arms), modifies=["score"], name="br"), name="p")
    out = assert_equivalent(pipeline, pl.DataFrame({"x": [5.0, 25.0], "v": came}))
    assert out["v"].to_list() == ([came[0], computed] if swapped else [computed, came[1]])
