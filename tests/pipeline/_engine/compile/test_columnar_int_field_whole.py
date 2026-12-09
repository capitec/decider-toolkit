"""A float in a `Columnar[Item]` int field must be whole: 2.0 is read as 2, 2.7 is refused, never truncated."""
from typing import TypedDict

import polars as pl
import pytest

from decikit.exceptions import NotIntegralError
from decikit.pipeline.steps import flow, step
from decikit.types import Columnar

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
