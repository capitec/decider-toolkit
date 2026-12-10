"""A float in a `Columnar[Item]` int field must be whole: 2.0 is read as 2, 2.7 is refused, never truncated."""
from typing import TypedDict

import decimal

import polars as pl
import pytest

from decikit.exceptions import NotIntegralError
from decikit.pipeline.steps import flow, step
from decikit.types import Columnar
from decikit.types.decimal import Currency, Decimal

ENGINES = ["interpreted", "stepped", "fused"]


class Item(TypedDict):
    qty: int


def total_qty(items: Columnar[Item]) -> float:
    t = 0.0
    for j in range(len(items.qty)):
        t += items.qty[j]
    return t


def items_of(qty, rows):
    return pl.DataFrame({"items": [[{"qty": q}] for q in qty] * rows})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("rows", [1, 300])
@pytest.mark.parametrize("bad", [2.7, float("nan"), float("inf")])
def test_frame_refuses_a_float_that_is_not_whole(engine, rows, bad):
    with pytest.raises(NotIntegralError, match="field 'qty' in item 0 of row 1 "):
        flow(step(total_qty)).run(items_of([3.0, bad], rows), engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_record_refuses_a_float_that_is_not_whole(engine):
    with pytest.raises(NotIntegralError, match="field 'qty' in item 1 of row 0 "):
        flow(step(total_qty)).run({"items": [{"qty": 2.0}, {"qty": 2.7}]}, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("rows", [1, 300])
def test_whole_floats_are_read_as_ints(engine, rows):
    got = flow(step(total_qty)).run(items_of([2.0, 3.0], rows), engine=engine)["total_qty"].to_list()
    assert got == [2.0, 3.0] * rows


class PriceItem(TypedDict):
    price: float


def total_price(items: Columnar[PriceItem]) -> float:
    t = 0.0
    for j in range(len(items.price)):
        t += items.price[j]
    return t


def decimal_items(values, rows):
    one = [{"qty": v} for v in values]
    return pl.DataFrame({"items": pl.Series([one] * rows, dtype=pl.List(pl.Struct({"qty": pl.Decimal(10, 2)})))})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("rows", [1, 300])
def test_frame_refuses_a_fractional_decimal_in_an_int_field(engine, rows):
    frame = decimal_items([decimal.Decimal("3.00"), decimal.Decimal("1.50")], rows)
    with pytest.raises(NotIntegralError, match="field 'qty' in item 1 of row 0 "):
        flow(step(total_qty)).run(frame, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("make", [decimal.Decimal, Decimal, Currency])
def test_record_refuses_a_fractional_decimal_in_an_int_field(engine, make):
    with pytest.raises(NotIntegralError, match="field 'qty' in item 1 of row 0 "):
        flow(step(total_qty)).run({"items": [{"qty": make("2.00")}, {"qty": make("1.50")}]}, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("rows", [1, 300])
def test_whole_decimals_are_read_as_ints(engine, rows):
    frame = decimal_items([decimal.Decimal("2.00"), decimal.Decimal("3.00")], rows)
    assert flow(step(total_qty)).run(frame, engine=engine)["total_qty"].to_list() == [5.0] * rows
    got = flow(step(total_qty)).run({"items": [{"qty": Decimal("2.00")}, {"qty": Decimal("3")}]}, engine=engine)
    assert got["total_qty"] == 5.0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("make", [decimal.Decimal, Decimal, Currency])
def test_decimals_in_a_float_field_are_converted_not_truncated(engine, make):
    got = flow(step(total_price)).run({"items": [{"price": make("1.50")}, {"price": make("2.25")}]}, engine=engine)
    assert got["total_price"] == 3.75
    frame = pl.DataFrame({"items": pl.Series([[{"price": decimal.Decimal("1.50")}, {"price": decimal.Decimal("2.25")}]] * 300,
                                             dtype=pl.List(pl.Struct({"price": pl.Decimal(10, 2)})))})
    assert flow(step(total_price)).run(frame, engine=engine)["total_price"].to_list() == [3.75] * 300


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("rows", [2, 300])
@pytest.mark.parametrize("qty", [1e20, -1e20, 2.0 ** 63])
def test_a_float_past_int64_in_an_int_field_is_refused_whatever_the_batch_size(engine, rows, qty):
    frame = pl.DataFrame({"items": [[{"qty": qty}]] * rows})
    with pytest.raises(OverflowError):
        flow(total_qty, name="p").run(frame, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_the_smallest_int64_given_as_a_float_is_read(engine):
    frame = pl.DataFrame({"items": [[{"qty": -(2.0 ** 63)}]] * 300})
    assert flow(total_qty, name="p").run(frame, engine=engine)["total_qty"].to_list() == [-(2.0 ** 63)] * 300
