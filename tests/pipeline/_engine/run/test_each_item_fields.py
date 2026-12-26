"""The names an `each` body takes from its item: the body gives each item what it gives a record of its own."""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import polars as pl
import pytest

from decikit.exceptions import MissingInputError, WiringError
from decikit.lab.testing import assert_equivalent
from decikit.pipeline import branch, each, flow, frame_step, loop, missing_as, step
from decikit.pipeline._engine.wiring import resolve
from decikit.types import Currency

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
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


@frame_step(reads=[], writes={"tag": int})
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


FILLS = {"int": (int, 7), "float": (float, 7.5), "bool": (bool, True), "str": (str, "none"),
         "Currency": (Currency, Decimal("7.5")), "date": (date, date(2026, 1, 31))}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("count", [2, 600], ids=["python-path", "vectorised-path"])
@pytest.mark.parametrize("item", [{"k": 1, "q": None}, {"k": 1}], ids=["null", "absent"])
@pytest.mark.parametrize("kind, fill", FILLS.values(), ids=FILLS)
def test_a_field_no_item_has_a_value_for_is_null_filled_or_missing(kind, fill, item, count, engine):
    def given(q) -> bool:
        return q is not None

    def filled(q=missing_as(fill)) -> bool:
        return q == fill

    def needed(q) -> bool:
        return True

    for f, annotation in ((given, kind | None), (filled, kind), (needed, kind)):
        f.__annotations__["q"] = annotation
    frame = pl.DataFrame({"items": [[item] * count] * 2})
    out = on_items(flow(given, filled, name="b")).run(frame, engine=engine)["items"].to_list()
    assert out == [[{**item, "given": False, "filled": True}] * count] * 2
    with pytest.raises(MissingInputError, match="'q'"):
        on_items(needed).run(frame, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("count", [2, 600], ids=["python-path", "vectorised-path"])
def test_a_branch_keeps_a_field_that_is_null_in_every_item(count, engine):
    def unknown(months: int | None) -> bool:
        return months is None

    body = flow(branch(promo, settle, modifies=["months", "status"], name="promo"), unknown, name="b")
    item = {"is_promo": False, "months": None}
    out = on_items(body).run(pl.DataFrame({"items": [[item] * count] * 2}), engine=engine)
    assert out["items"].to_list() == [[{**item, "status": None, "unknown": True}] * count] * 2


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


@pytest.mark.parametrize("engine", ENGINES)
def test_a_name_a_nested_each_reads_inside_an_arm_is_not_hidden_from_the_outer_item(engine):
    split = flow(each("parts", flow(plus_one, name="part"), name="parts"), scratch, name="split")
    noted = branch(owes, split, scratch, modifies=["scratch"], name="noted")
    body = branch(promo, free, noted, modifies=["price"], name="promo")
    items = [{**item, "parts": [{"price": 2.0}]} for item in ITEMS]
    out = on_items(body).run(pl.DataFrame({"items": [items]}), engine=engine)["items"].to_list()[0]
    assert field(out, "price") == [0.0, 7.0]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_field_read_before_an_arm_rewrites_it_for_itself_is_still_the_items_own_after_it(engine):
    discounted = branch(promo, flow(half, plus_one, name="cut"), flow(half, half.named("quarter"), plus_one, name="keen"),
                        modifies=["plus_one"], name="promo")
    pipeline = on_items(flow(discounted, order_total, name="body").emit("price"))
    items = pipeline.run(pl.DataFrame({"items": [ITEMS]}), engine=engine)["items"].to_list()[0]
    assert field(items, "plus_one") == [3.5, 2.75]
    assert field(items, "price") == [5.0, 7.0] and field(items, "order_total") == [10.0, 14.0]


def test_an_emit_inside_an_item_checks_for_a_typo_and_adds_no_input():
    with pytest.raises(WiringError, match="Did you mean 'plus_one'"):
        resolve(on_items(flow(plus_one, name="inner").emit("plus_on")))
    unread = resolve(on_items(flow(plus_one, name="inner").emit("sku")))
    assert [i.name for i in unread.inputs] == ["items"]


@step(output="months")
def pay(months: int) -> int:
    return months - 1


@step(output="paid")
def count(paid: int) -> int:
    return paid + 1


def repaid(*body):
    return loop(owes, flow(*body, name="body"), carries=["months", "paid"], max_iterations=9, name="repaid")


def writes(name, kind, value, called="other"):
    """A step writing `value` of type `kind` as `name`."""
    def other():
        return value
    other.__annotations__["return"] = kind
    return step(other, output=name, name=called)


@step(output="price")
def as_text(price: float) -> str:
    return f"R{price}"


LOANS = [{**item, "months": months, "paid": 0} for item, months in zip(ITEMS, (3, 0))]
TYPED_BODIES = {
    "a loop": (repaid(count, pay), "months", [0, 0]),
    "a branch": (keep, "price", [0.0, 7.0]),
}
OTHERS = {"text": (str, "n/a"), "a flag": (bool, True), "a fraction": (float, 1.5), "a count": (int, 4)}
PLACES = {
    "a later step": lambda body, other: (on_items(body), other),
    "another each": lambda body, other: (on_items(body), each("others", flow(other, name="one"), name="others")),
    "a nested each": lambda body, other: (
        on_items(flow(body, each("parts", flow(other, name="part"), name="parts"), name="body")),),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("place", PLACES.values(), ids=PLACES)
@pytest.mark.parametrize("other", OTHERS.values(), ids=OTHERS)
@pytest.mark.parametrize("body, name, expected", TYPED_BODIES.values(), ids=TYPED_BODIES)
def test_a_step_outside_the_item_does_not_decide_the_type_of_its_field(body, name, expected, other, place, engine):
    record = {"items": [{**loan, "parts": [{"k": 1}]} for loan in LOANS], "others": [{"k": 1}]}
    pipeline = flow(*place(body, writes(name, *other)), name="p")
    outs = [pipeline.run(record, engine=engine), *pipeline.run(pl.DataFrame([record]), engine=engine).to_dicts()]
    for out in outs:
        got = field(out["items"], name)
        assert got == expected and not any(isinstance(v, bool) for v in got)
        if name == "months":
            assert field(out["items"], "paid") == [3, 0]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("body, name, expected", [
    (flow(repaid(count, pay), writes("months", str, "n/a"), name="b"), "paid", [3, 0]),
    (repaid(count, pay, branch(owes, flow(writes("months", str, "n/a"), writes("note", str, "x", "note"), name="hides"),
                               writes("note", str, "y", "note"), modifies=["note"], name="noted")), "months", [0, 0]),
    (flow(keep, as_text, name="b"), "price", ["R0.0", "R7.0"]),
], ids=["after the loop", "hidden in the loop", "after the branch"])
def test_a_later_step_of_the_item_does_not_decide_the_type_of_its_field(engine, body, name, expected):
    pipeline = on_items(body)
    for out in (pipeline.run({"items": LOANS}, engine=engine),
                pipeline.run(pl.DataFrame({"items": [LOANS]}), engine=engine).to_dicts()[0]):
        assert field(out["items"], name) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_what_an_item_writes_does_not_decide_the_type_of_an_order_column(engine):
    pipeline = flow(keep, each("items", flow(writes("price", str, "free"), name="item"), name="items"), name="p")
    record = {"is_promo": False, "price": 7.5, "items": [{"k": 1}]}
    for out in (pipeline.run(record, engine=engine), pipeline.run(pl.DataFrame([record]), engine=engine).to_dicts()[0]):
        assert out == {"is_promo": False, "price": 7.5, "items": [{"k": 1, "price": "free"}]}
