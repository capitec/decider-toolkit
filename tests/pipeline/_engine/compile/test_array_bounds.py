"""An index past the end of a numpy array in a step is an IndexError in every engine, never other memory."""
from typing import TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.pipeline import ParamTable, branch, flow, helper, param_table, step
from decikit.types import Columnar

ENGINES = ["interpreted", "stepped", "fused", "polars"]
RATES = np.array([0.1, 0.2, 0.3])


class Item(TypedDict):
    price: float


class Priced(TypedDict):
    rate: float


def first_price(items: Columnar[Item]) -> float:
    return items.price[0]


def last_price(items: Columnar[Item]) -> float:
    return items.price[-1]


def table_rate(k: int, t: ParamTable = param_table({"rate": float}, default=[{"rate": 0.1}, {"rate": 0.2}])) -> float:
    return t.rate[k]


def global_rate(k: int) -> float:
    return RATES[k]


def rate_from_the_end(k: int) -> float:
    return RATES[-k]


@helper(signatures=[((int,), float)])
def rate_at(k: int) -> float:
    return RATES[k]


def helper_rate(k: int) -> float:
    return rate_at(k)


def picked_rates(k: int) -> float:
    return RATES[np.array([0, k])].sum()


def rate_rows(k: int) -> Columnar[Priced]:
    return [(RATES[k],)]


def written(k: int) -> float:
    # The write past the end of `low` lands in `totals`, so an unchecked one is wrong but harmless.
    totals = np.zeros(100)
    low = totals[:3]
    low[k] += 1.0
    return totals.sum()


def is_large(k: int) -> bool:
    return k > 2


in_a_branch = branch(is_large, step(global_rate, output="rate"), step(table_rate, output="rate"),
                     modifies=["rate"], name="in_a_branch")
BY_INDEX = [table_rate, global_rate, rate_from_the_end, helper_rate, picked_rates, rate_rows, written, in_a_branch]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("node", BY_INDEX, ids=lambda s: getattr(s, "__name__", "in_a_branch"))
def test_an_index_past_the_end_is_an_index_error(node, engine):
    exe = flow(node, name="p").compile(engine)
    with pytest.raises(IndexError):
        exe.run({"k": 5})
    with pytest.raises(IndexError):
        exe.run(pl.DataFrame({"k": [1] * 299 + [5]}))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("node", [first_price, last_price])
def test_a_row_without_items_never_reads_another_rows_items(node, engine):
    exe = flow(node, name="p").compile(engine)
    with pytest.raises(IndexError):
        exe.run({"items": []})
    with pytest.raises(IndexError):
        exe.run(pl.DataFrame({"items": [[{"price": 1.0}], [], [{"price": 7.0}]] * 100}))


@pytest.mark.parametrize("engine", ENGINES)
def test_an_index_inside_the_array_or_counted_from_its_end_is_read(engine):
    items = [{"price": 1.0}, {"price": 7.0}]
    exe = flow(first_price, last_price, global_rate, rate_from_the_end, name="p").compile(engine)
    got = exe.run({"items": items, "k": 2})
    want = {"first_price": 1.0, "last_price": 7.0, "global_rate": 0.3, "rate_from_the_end": 0.2}
    assert {name: got[name] for name in want} == want
    frame = exe.run(pl.DataFrame({"items": [items] * 300, "k": [2] * 300}))
    assert frame.select(list(want)).unique().to_dicts() == [want]
