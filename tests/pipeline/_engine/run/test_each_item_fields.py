"""The names an `each` body takes from its item: the body gives each item what it gives a record of its own."""
from __future__ import annotations

import polars as pl
import pytest

from decikit.exceptions import MissingInputError, WiringError
from decikit.lab.testing import assert_equivalent
from decikit.pipeline import branch, each, flow, frame_step, loop, missing_as, step
from decikit.pipeline._engine.wiring import resolve

ENGINES = ("interpreted", "stepped", "fused", "polars")
ITEMS = [{"price": 5.0, "is_promo": True, "months": 2, "status": 1},
         {"price": 7.0, "is_promo": False, "months": 0, "status": 4}]


def promo(is_promo: bool) -> bool:
    return is_promo


@step(output="price")
def free() -> float:
    return 0.0


@step(output="price")
def half(price: float = missing_as(100.0)) -> float:
    return price * 0.5


@step(output="plus_one")
def plus_one(price: float | None) -> float:
    return -1.0 if price is None else price + 1


def owes(months: int) -> bool:
    return months > 0


@step(outputs=("months", "status"))
def settle(months: int) -> tuple[int, int]:
    return 0, 9


keep = branch(promo, free, modifies=["price"], name="promo")
settled = loop(owes, settle, carries=["months", "status"], max_iterations=5, name="settled")

BODIES = {
    "a branch keeps the item's value": (keep, "price", [0.0, 7.0]),
    "a step reads the kept value": (flow(keep, plus_one, name="kept"), "plus_one", [1.0, 8.0]),
    "a later arm reads what an earlier arm writes": (
        branch(promo, free, half, modifies=["price"], name="promo"), "price", [0.0, 3.5]),
    "a branch in an arm keeps it": (
        branch(owes, free, keep, modifies=["price"], name="owes"), "price", [0.0, 7.0]),
    "a loop starts from a value its body writes first": (settled, "status", [9, 4]),
    "a relabelled branch keeps the value under its old name": (
        flow(keep, name="kept").relabel(writes={"price": "cost"}), "cost", [0.0, 7.0]),
}


def on_items(body, *before):
    return flow(*before, each("items", flow(body, name="item"), name="items"), name="order")


def field(items, name):
    return [item[name] for item in items]


@pytest.mark.parametrize("copies", [1, 300], ids=["python-path", "vectorised-path"])
@pytest.mark.parametrize("body, name, expected", BODIES.values(), ids=BODIES)
def test_a_body_gives_an_item_what_it_gives_a_record_of_its_own(body, name, expected, copies):
    assert [flow(body, name="alone").run(item)[name] for item in ITEMS] == expected
    out = assert_equivalent(on_items(body), pl.DataFrame({"items": [ITEMS * copies] * 2}))
    assert [field(items, name) for items in out["items"].to_list()] == [expected * copies] * 2


@pytest.mark.parametrize("body", [body for body, _, _ in BODIES.values()], ids=BODIES)
def test_an_items_field_is_not_an_input_of_the_pipeline(body):
    assert [i.name for i in resolve(on_items(body)).inputs] == ["items"]


@step(output="price")
def order_price() -> float:
    return 999.0


@step(output="order_total")
def order_total(price: float) -> float:
    return price * 2


@frame_step
def tagged(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(tag=pl.lit(1))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("before, order, expected", [
    ((order_price,), {}, {"price": 999.0}),
    ((order_total,), {"price": 3.0}, {"price": 3.0, "order_total": 6.0}),
    ((), {"price": 3.0}, {"price": 3.0}),
    ((tagged,), {}, {"tag": 1}),
], ids=["a step wrote the name", "a step read a column of the name", "an unread column of the name", "a frame step"])
def test_the_orders_own_names_do_not_reach_its_items(engine, before, order, expected):
    pipeline = on_items(keep, *before)
    record = {**order, "items": ITEMS}
    for out in (pipeline.run(record, engine=engine), pipeline.run(pl.DataFrame([record]), engine=engine).to_dicts()[0]):
        assert field(out.pop("items"), "price") == [0.0, 7.0]
        assert out == expected


@pytest.mark.parametrize("count", [2, 1100], ids=["python-path", "vectorised-path"])
def test_a_kept_field_no_item_has_is_null(count):
    items = [{"is_promo": k % 2 == 0} for k in range(count)]
    out = assert_equivalent(on_items(keep), pl.DataFrame({"items": [items, items[:1]]}))
    assert out["items"].to_list()[0][:2] == [{"is_promo": True, "price": 0.0}, {"is_promo": False, "price": None}]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("count", [2, 1100], ids=["python-path", "vectorised-path"])
def test_a_required_field_no_item_has_is_a_missing_input(engine, count):
    frame = pl.DataFrame({"items": [[{"is_promo": True}] * count, [{"is_promo": True}]]})
    with pytest.raises(MissingInputError, match="'months'"):
        on_items(settled).run(frame, engine=engine)


def test_a_nested_each_leaves_the_outer_items_field_alone():
    entity = flow(each("items", flow(keep, name="item"), name="items"), plus_one, keep, name="entity")
    entities = [{"price": 1.0, "is_promo": False, "items": ITEMS}, {"price": 2.0, "is_promo": True, "items": ITEMS[1:]}]
    pipeline = flow(each("entities", entity, name="entities"), name="p")
    out = assert_equivalent(pipeline, pl.DataFrame({"entities": [entities]}))
    got = out["entities"].to_list()[0]
    assert field(got, "price") == [1.0, 0.0]
    assert field(got, "plus_one") == [2.0, 3.0]
    assert [field(e["items"], "price") for e in got] == [[0.0, 7.0], [7.0]]


@step(output="scratch")
def scratch() -> float:
    return 1.0


@step(output="reads_scratch")
def reads_scratch(scratch: float) -> float:
    return scratch


@pytest.mark.parametrize("arm, after", [
    (half, ()),
    (flow(reads_scratch, half, name="reading"), ()),
    (half, (each("parts", flow(scratch, name="part"), name="parts"),)),
], ids=["unread", "read by an arm", "a nested each writes it too"])
def test_a_name_hidden_in_an_items_branch_is_still_refused_after_it(arm, after):
    hides = branch(promo, flow(scratch, free, name="writing"), arm, modifies=["price"], name="promo")
    with pytest.raises(WiringError, match="is inside branch .*'scratch' is not visible after it"):
        resolve(on_items(flow(hides, *after, reads_scratch, name="body")))


def test_an_emit_inside_an_item_checks_for_a_typo_and_adds_no_input():
    with pytest.raises(WiringError, match="Did you mean 'plus_one'"):
        resolve(on_items(flow(plus_one, name="inner").emit("plus_on")))
    unread = resolve(on_items(flow(plus_one, name="inner").emit("sku")))
    assert [i.name for i in unread.inputs] == ["items"]
