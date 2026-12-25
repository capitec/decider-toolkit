"""A list or dict input mixing ints and floats is one column of floats, wherever a record becomes a frame."""
import polars as pl
import pytest
from typing_extensions import TypedDict

from decikit.pipeline._engine.run.loose import rows_frame
from decikit.pipeline.steps import each, flow, frame_step
from decikit.types import Columnar

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")


class Item(TypedDict):
    n: int
    amt: float


def total(items: list[Item]) -> float:
    return float(sum(i["amt"] for i in items))


def goods_total(goods: Columnar[Item]) -> float:
    t = 0.0
    for j in range(len(goods.amt)):
        t += goods.amt[j]
    return t


def spread(xs: list[float]) -> float:
    return float(max(xs) - min(xs))


def loose_total(limits: dict) -> float:
    return float(sum(x["cap"] for x in limits["steps"]))


@frame_step(reads=["score"], writes={"rank": pl.Float64})
def rank(df):
    return df.with_columns(rank=pl.col("score").rank())


ITEMS = [{"n": 1, "amt": 1}, {"n": 2, "amt": 2.5}]
RECORD = {"score": 640, "items": ITEMS, "goods": ITEMS, "xs": [1, 2.5],
          "limits": {"steps": [{"cap": 3}, {"cap": 0.5}]}}


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
def test_a_record_mixing_ints_and_floats_answers_the_same_with_a_frame_step(engine):
    steps = [total, goods_total, spread, loose_total]
    for pipeline in (flow(*steps, name="p"), flow(*steps, rank, name="p")):
        out = pipeline.run(RECORD, engine=engine)
        assert [out[s.__name__] for s in steps] == [3.5, 3.5, 1.5, 3.5]
        assert {k: out[k] for k in RECORD} == RECORD
        assert [type(i["n"]) for i in out["items"]] == [int, int]


def test_each_reads_an_item_field_mixing_ints_and_floats_beside_a_frame_step(bind):
    def doubled(amt: float) -> float:
        return amt * 2

    out = bind(flow(spread, rank, each("items", flow(doubled, name="one")))).run(RECORD)
    assert [i["doubled"] for i in out["items"]] == [2.0, 5.0]


@pytest.mark.parametrize("value, want", [
    ([1, None, 2.5], [1.0, None, 2.5]),
    ([True, 2.5], [1.0, 2.5]),
    ([True, 2], [1, 2]),
    ([[1], [2, 2.5]], [[1.0], [2.0, 2.5]]),
    ([{"a": [1, 0.5], "b": 1}, {"b": 2}], [{"a": [1.0, 0.5], "b": 1}, {"a": None, "b": 2}]),
])
def test_only_the_numbers_of_a_field_that_mixes_them_widen(value, want):
    got = rows_frame([{"x": value, "id": 2**53 + 1}])
    assert repr(got.row(0, named=True)) == repr({"x": want, "id": 2**53 + 1})


@pytest.mark.parametrize("value", [[1, "a"], [1, 2.5, "a"], [2.5, "1"], [2**53 + 1, 2.5]])
def test_a_list_no_number_column_holds_exactly_is_still_refused(value):
    with pytest.raises(TypeError, match="unexpected value"):
        rows_frame([{"x": value}])
