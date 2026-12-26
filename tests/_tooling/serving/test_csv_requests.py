"""A CSV body carries no types: an input the pipeline declares as text keeps the characters it was sent with."""
import datetime as dt
import enum
import json
from typing import Literal

import polars as pl
import pytest

from decikit._tooling.serving import RequestHandler
from decikit._tooling.serving._parse import dummy
from decikit.analytics.trees import TreeConfig
from decikit.pipeline._engine.boundary.errors import ArrowKindError
from decikit.pipeline.config import JsonFileStore
from decikit.pipeline.steps import flow, frame_step
from decikit.pipeline.steps.scorecard import PointsStep
from decikit.types import Text

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")


def optional(postal: str | None) -> str:
    return "north" if postal == "0071" else "other"


def plain(postal: str) -> str:
    return "north" if postal == "0071" else "other"


def choice(postal: Literal["0071", "0820"]) -> str:
    return "north" if postal == "0071" else "other"


def choice_or_none(postal: Literal["0071", "0820"] | None) -> str:
    return "north" if postal == "0071" else "other"


class Region(str, enum.Enum):
    north = "0071"
    other = "0820"


def member(postal: Region) -> str:
    return {Region.north: "north", Region.other: "other"}[postal]


def span(postal: Text) -> float:
    return 1.0 if postal == "0071" else 0.0


def raw(postal: bytes) -> str:
    return "north" if postal == b"0071" else "other"


@pytest.fixture(params=["interpreted", "stepped", "fused"])
def handler(tmp_path, request):
    def build(*steps):
        store = JsonFileStore(basepath=str(tmp_path / "configs"))
        store.create_version({"params": {}})
        h = RequestHandler(store, flow(*steps, name="p"), engine=request.param)
        h.stage()
        h.activate()
        return h
    return build


def _send(handler, body, kind="text/csv"):
    return json.loads(handler.process_fn(body, "application/json", kind).content)


@pytest.mark.parametrize("step", [plain, optional, choice, choice_or_none, member, span, raw])
def test_a_csv_code_keeps_its_leading_zeros_as_the_same_json_does(handler, step):
    h = handler(step)
    rows = [{"postal": "0071", "n": 1}, {"postal": "0820", "n": 2}]
    out = _send(h, b"postal,n\n0071,1\n0820,2\n")
    assert out == _send(h, json.dumps(rows).encode(), "application/json")
    assert [r["n"] for r in out] == [1, 2]   # a column no input declares as text is still inferred
    assert out[0][step.__name__] in ("north", 1.0) and out[1][step.__name__] in ("other", 0.0)


def test_a_code_a_tree_or_a_typed_frame_step_reads_keeps_its_leading_zeros(handler):
    tree = TreeConfig(name="t", tree={
        "type": "flat_rule",
        "rule": {"rule": {"type": "unary", "condition": {"op": "string_match", "feature": "postal", "patterns": ["0071"]},
                          "then": {"type": "leaf", "result_idx": 0}}},
        "output": {"data": [{"r": 1}], "default": {"r": 0}, "dtypes": [["r", "Int64"]]}})
    assert [r["r"] for r in _send(handler(tree), b"postal\n0071\n0820\n")] == [1, 0]
    counted = frame_step(lambda df: df.with_columns(n=pl.len()), name="counted", reads={"postal": str}, writes={"n": int})
    assert [r["plain"] for r in _send(handler(counted, plain), b"postal\n0071\n0820\n")] == ["north", "other"]


@pytest.mark.parametrize("cell, points", [("-999", 9.0), ("True", 8.0), ("NaN", 5.0), ("0820", -1.0)])
def test_a_step_reading_a_scorecards_column_as_text_never_changes_its_score(handler, cell, points):
    card = PointsStep.model_validate({"name": "card", "variables": [{
        "type": "scored", "variable_name": "postal", "default": {"value": -1}, "missing": {"value": 5},
        "bins": [{"value": 7, "items": ["0071", "A12"]}, {"value": 8, "items": ["true"]}, {"value": 9, "items": [-999]}]}]})
    body = f"postal\n{cell}\n{cell}\n".encode()
    assert [r["score"] for r in _send(handler(card), body)] == [points] * 2
    both = handler(card, optional)
    with pytest.raises(ArrowKindError, match="input 'postal' .*is declared str but got"):
        _send(both, body)
    assert [(r["score"], r["optional"]) for r in _send(both, b"postal\n0071\nA12\n")] == [(7.0, "north"), (7.0, "other")]


def test_text_after_a_hundred_csv_codes_is_still_text(handler):
    out = _send(handler(plain), b"postal\n" + b"0071\n" * 150 + b"A12\n")
    assert [r["plain"] for r in out] == ["north"] * 150 + ["other"]


def test_a_blank_csv_cell_is_missing_text(handler):
    assert [r["optional"] for r in _send(handler(optional), b"postal,n\n0071,1\n,2\n")] == ["north", "other"]


def test_a_type_with_no_json_form_and_a_choice_warm_up_without_a_sample(handler):
    def opens(at: dt.time, grade: Literal["a", "b"], wait: dt.timedelta) -> bool:
        return at.hour == 0 and grade == "a" and wait == dt.timedelta(0)

    handler(opens)
    assert [dummy(a) for a in (dt.time, dt.timedelta, Literal["a", "b"], Literal[3], Literal[None, "a"], Region)] == [
        dt.time(0), dt.timedelta(0), "a", 3, "a", "0071"]
