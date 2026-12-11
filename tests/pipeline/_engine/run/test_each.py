"""`each`: run a child flow on every element of a list column, writing the enriched list back."""
from __future__ import annotations

from decimal import Decimal as StdDecimal
from typing import TypedDict

import polars as pl
import pytest

from decikit.pipeline.steps import branch, each, flow
from decikit.pipeline._engine.run import Engine, FusedEngine, InterpretedEngine
from decikit.pipeline._engine.params import missing_as, param
from decikit.types import Columnar, Currency
from decikit.lab.testing import assert_equivalent

MODES = ("interpreted", "stepped", "fused")


def heavy(weight: float = missing_as(0.0), heavy_kg: float = param(20.0)) -> bool:
    return weight > heavy_kg


def pipeline():
    return flow(each("items", flow(heavy, name="item"), name="items"), name="order")


FRAME = pl.DataFrame({"items": [[{"weight": 5.0}, {"weight": 25.0}], [], [{"weight": 40.0}]]})


def test_each_adds_child_outputs_as_fields():
    out = assert_equivalent(pipeline(), FRAME)
    assert out["items"].to_list() == [
        [{"weight": 5.0, "heavy": False}, {"weight": 25.0, "heavy": True}],
        [],
        [{"weight": 40.0, "heavy": True}],
    ]


def test_a_null_list_reads_as_no_items():
    frame = pl.DataFrame({"items": [[{"weight": 5.0}], None]})
    out = assert_equivalent(pipeline(), frame)
    assert out["items"].to_list() == [[{"weight": 5.0, "heavy": False}], []]


@pytest.mark.parametrize("record", ({"items": []}, {"items": None}))
def test_empty_and_null_lists_on_a_single_record_give_no_items(record):
    exe = FusedEngine().bind(pipeline())
    assert exe.run(record)["items"] == []


def test_the_childs_params_are_tunable_through_the_parent_document():
    exe = InterpretedEngine().bind(pipeline())
    record = {"items": [{"weight": 25.0}]}
    assert exe.run(record)["items"] == [{"weight": 25.0, "heavy": True}]
    params = {"order": {"items": {"heavy_kg": 30.0}}}
    assert exe.run(record, params=params)["items"] == [{"weight": 25.0, "heavy": False}]
    assert exe.plan is not None  # smoke: the hoisted param is part of the schema


def test_a_missing_item_field_uses_the_childs_fill():
    frame = pl.DataFrame({"items": [[{"weight": None}]]},
                         schema={"items": pl.List(pl.Struct({"weight": pl.Float64}))})
    out = assert_equivalent(pipeline(), frame)
    assert out["items"].to_list() == [[{"weight": None, "heavy": False}]]


@pytest.mark.parametrize("mode", MODES)
def test_an_item_dict_missing_the_key_entirely_uses_the_childs_fill(mode):
    exe = Engine.resolve(mode)().bind(pipeline())
    assert exe.run({"items": [{}]})["items"] == [{"heavy": False}]


class Item(TypedDict):
    weight: float
    heavy: bool


def bundle_total(items: Columnar[Item]) -> float:
    total = 0.0
    for j in range(len(items.weight)):
        if items.heavy[j]:
            total += items.weight[j]
    return total


@pytest.mark.parametrize("mode", MODES)
def test_a_parent_step_reads_the_enriched_list_as_columnar(mode):
    p = flow(each("items", flow(heavy, name="item"), name="items"),
             bundle_total, name="order")
    exe = Engine.resolve(mode)().bind(p)
    assert exe.run(FRAME)["bundle_total"].to_list() == [25.0, 0.0, 40.0]


def test_parent_frame_columns_are_not_injected_into_items():
    frame = pl.DataFrame({"order_id": [1, 2], "items": [[{"weight": 5.0}, {"weight": 25.0}], []]})
    exe = FusedEngine().bind(pipeline())
    result = exe.run(frame)["items"].to_list()
    assert result == [[{"weight": 5.0, "heavy": False}, {"weight": 25.0, "heavy": True}], []]


def test_a_parent_step_reads_the_enriched_list_as_columnar_past_the_arrow_threshold():
    from decikit.pipeline._engine.compile.rows import ARROW_ROWS

    frame = pl.DataFrame({"items": [[{"weight": float(i % 3)}, {"weight": 30.0}] for i in range(ARROW_ROWS + 4)]})
    p = flow(each("items", flow(heavy, name="item"), name="items"), bundle_total, name="order")
    exe = FusedEngine().bind(p)
    assert exe.run(frame)["bundle_total"].to_list() == [30.0] * (ARROW_ROWS + 4)


def doubled(amount: Currency) -> Currency:
    return amount * 2


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [1, 1100], ids=["per item", "past the arrow threshold"])
def test_a_decimal_item_field_reads_as_its_value_not_its_whole_part(mode, n):
    pipe = flow(each("items", flow(doubled, name="item"), name="items"), name="order")
    df = pl.DataFrame({"items": [[{"amount": StdDecimal("1.25")}] * n] * 2},
                      schema={"items": pl.List(pl.Struct({"amount": pl.Decimal(18, 2)}))})
    out = pipe.compile(mode).run(df)["items"].to_list()
    assert {float(item["doubled"]) for row in out for item in row} == {2.5}
    assert pipe.compile(mode).run({"items": [{"amount": StdDecimal("1.25")}]})["items"][0]["doubled"] == Currency("2.5")


def flagged(vip: bool) -> bool:
    return vip


def priced(price: float) -> float:
    return price


def counted(count: int) -> int:
    return count


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("step, field, text", [(flagged, "vip", "False"), (priced, "price", "1.5"),
                                               (counted, "count", "2")], ids=["bool", "float", "int"])
def test_text_in_an_item_field_declared_a_number_is_refused(mode, step, field, text):
    exe = flow(each("items", flow(step, name="item"), name="items"), name="order").compile(mode)
    for data in ({"items": [{field: text}]}, pl.DataFrame({"items": [[{field: text}]]}),
                 pl.DataFrame({"items": [[{field: text}] * 1100]})):
        with pytest.raises(TypeError, match=f"'{field}'"):
            exe.run(data)


def many(n: int) -> bool:
    return n > 1


def test_an_each_inside_a_branch_runs_on_every_engine():
    pipe = flow(branch(many, each("items", flow(heavy, name="item"), name="items"), modifies=["items"],
                       name="when_many"), name="order")
    df = FRAME.with_columns(n=pl.Series([2, 0, 5]))
    out = assert_equivalent(pipe, df)
    assert [[i.get("heavy") for i in row] for row in out["items"].to_list()] == [[False, True], [], [True]]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("copies", [1, 700], ids=["python-path", "vectorised-path"])
def test_a_null_element_is_an_item_with_null_fields(mode, copies):
    rows = [[{"weight": 5.0}, None], [{"weight": 25.0}]]
    schema = {"items": pl.List(pl.Struct({"weight": pl.Float64}))}
    exe = Engine.resolve(mode)().bind(pipeline())
    expected = [[{"weight": 5.0, "heavy": False}, {"weight": None, "heavy": False}], [{"weight": 25.0, "heavy": True}]]
    assert exe.run(pl.DataFrame({"items": rows * copies}, schema=schema))["items"].to_list()[:2] == expected
    assert exe.run({"items": rows[0]})["items"] == expected[0]
