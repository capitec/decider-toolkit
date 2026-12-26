"""An amount inside an item, a list or a dict reaches a frame's column exactly, whatever the engine or the size."""
from __future__ import annotations

from decimal import Decimal as D
from typing import TypedDict

import polars as pl
import pytest

from decikit.pipeline.steps import allow_fallback, each, flow
from decikit.types.decimal import Currency, Decimal

ENGINES = ("interpreted", "stepped", "fused", "polars")
# 17 digits: past what a float holds.
BIG, WIDE = D("12345678901234.5678"), D("1234567890123456.78")


def total(a: Currency) -> Currency:
    return a + a


def fee(a: Decimal[18, 2]) -> Decimal[18, 2]:
    return a


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("n", [1, 1_500])
@pytest.mark.parametrize("fn, scale, value, want", [(total, 4, BIG, D("24691357802469.1356")), (fee, 2, WIDE, WIDE)],
                         ids=["currency", "decimal"])
def test_an_amount_each_item_returns_is_exact_and_a_decimal_column(engine, n, fn, scale, value, want):
    schema = {"items": pl.List(pl.Struct({"a": pl.Decimal(38, scale)}))}
    exe = flow(each("items", flow(fn, name="item"), name="each"), name="p").compile(engine)
    typed = pl.List(pl.Struct({"a": pl.Decimal(38, scale), fn.__name__: pl.Decimal(38, scale)}))

    out = exe.run(pl.DataFrame({"items": [[{"a": value}]] * n}, schema=schema))["items"]
    assert out.dtype == typed and out.to_list() == [[{"a": value, fn.__name__: want}]] * n
    empty = exe.run(pl.DataFrame({"items": [[]] * n}, schema=schema))["items"]
    assert empty.dtype == typed and empty.to_list() == [[]] * n


class Line(TypedDict):
    m: Currency


def lines(m: Currency) -> list[Line]:
    return [{"m": m}]


def amounts(m: Currency) -> list[Currency]:
    return [m]


def untyped(m: Currency) -> dict:
    return {"m": m, "all": [m]}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fn, dtype, want", [
    (lines, pl.List(pl.Struct({"m": pl.Decimal(38, 4)})), [{"m": BIG}]),
    (amounts, pl.List(pl.Decimal(38, 4)), [BIG]),
], ids=["a list of TypedDicts", "a list"])
def test_an_amount_inside_what_a_step_returns_is_exact_and_a_decimal_column(engine, fn, dtype, want):
    exe = flow(allow_fallback(fn), name="p").compile(engine)
    out = exe.run(pl.DataFrame({"m": [BIG, BIG]}))[fn.__name__]
    assert out.dtype == dtype and out.to_list() == [want, want]


def test_an_amount_inside_an_undeclared_dict_is_exact():
    out = flow(allow_fallback(untyped), name="p").compile("fused").run(pl.DataFrame({"m": [BIG]}))
    assert out["untyped"].to_list() == [{"m": BIG, "all": [BIG]}]
