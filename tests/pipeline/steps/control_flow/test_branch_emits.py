"""Emits inside a branch arm or an `each` item: a row outputs the value of the arm it took, an item keeps its own."""
import polars as pl
import pytest

from decikit.exceptions import WiringError
from decikit.lab.testing import assert_equivalent
from decikit.pipeline._engine.wiring import resolve
from decikit.pipeline.steps import branch, each, flow, step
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
