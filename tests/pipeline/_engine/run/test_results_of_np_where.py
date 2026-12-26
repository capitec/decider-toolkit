"""`np.where` and `np.select` make an array of no dimensions of one row's value: a step that returns one returns the value in it."""
import datetime as dt
from decimal import Decimal as D
from typing import TypedDict

import numpy as np
import polars as pl
import pytest
from numba.core.runtime import _nrt_python as nrt, rtsys

from decikit.exceptions import NotIntegralError
from decikit.pipeline.steps import allow_fallback, branch, each, flow, step
from decikit.types import Struct
from decikit.types.decimal import Currency

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
every_engine = pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
FRAME = pl.DataFrame({"x": [2.0, 0.5]})


class Priced(TypedDict):
    rate: float
    band: int


def rate(x: float) -> float:
    return np.where(x > 1, 0.5, 0.25)


def band(x: float) -> int:
    return np.where(x > 1, 5, 2)


def whole(x: float) -> int:
    return np.where(x > 1, 7.0, 2.0)


def late(x: float) -> bool:
    return np.where(x > 1, True, False)


def small(x: float) -> float | None:
    if x > 1:
        return None
    return np.where(x > 0, 0.25, 0.0)


@allow_fallback   # numba takes no numbers in `np.select`, and no kernel stores what the next five return
def tier(x: float) -> float:
    return np.select([x > 1, x > 0], [3.0, 2.0], 1.0)


@allow_fallback
def grade(x: float) -> str:
    return np.where(x > 1, "A", "B")


@allow_fallback
def fee(x: float) -> Currency:
    return np.where(x > 1, Currency(5), Currency(2))


@allow_fallback
def due(x: float) -> dt.date:
    return np.where(x > 1, dt.date(2024, 1, 1), dt.date(2024, 1, 2))


@allow_fallback
def priced(x: float) -> Priced:
    return {"rate": rate(x), "band": band(x)}


@allow_fallback
def struct(x: float) -> Struct[Priced]:
    return rate(x), band(x)


RECORDS = [{"rate": 0.5, "band": 5}, {"rate": 0.25, "band": 2}]


@every_engine
@pytest.mark.parametrize("fn, want", [
    (rate, [0.5, 0.25]), (band, [5, 2]), (whole, [7, 2]), (late, [True, False]), (small, [None, 0.25]), (tier, [3.0, 2.0]),
    (grade, ["A", "B"]), (fee, [D(5), D(2)]), (due, [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]), (priced, RECORDS),
    (struct, RECORDS),
], ids=lambda x: getattr(x, "__name__", ""))
def test_a_step_gives_the_value_in_the_array(engine, fn, want):
    exe = flow(fn, name="p").compile(engine)
    got = exe.run({"x": 2.0})[fn.__name__]
    assert got == want[0] and not isinstance(got, np.ndarray)
    assert exe.run(FRAME)[fn.__name__].to_list() == want


@every_engine
def test_each_of_two_outputs_a_condition_and_an_item_too(engine):
    @step(outputs=["rate", "band"])
    def both(x: float) -> tuple[float, int]:
        return np.where(x > 1, 0.5, 0.25), np.where(x > 1, 5, 2)

    def none(x: float) -> float:
        return 0.0

    arm = branch(late, step(rate, output="out"), step(none, output="out"), modifies=["out"], name="b")
    exe = flow(both, arm, each("items", flow(rate, tier, name="item"), name="items"), name="p").compile(engine)
    want = {"rate": 0.5, "band": 5, "out": 0.5, "items": [{"x": 2.0, "rate": 0.5, "tier": 3.0}]}
    record = {"x": 2.0, "items": [{"x": 2.0}]}
    assert exe.run(record).items() >= want.items()
    assert exe.run(pl.DataFrame([record])).to_dicts()[0].items() >= want.items()


def fraction(x: float) -> int:
    return np.where(x > 1, 7.5, 2.0)


def maybe_fraction(x: float) -> int | None:
    if x < 0:
        return None
    return np.where(x > 1, 7.5, 2.0)


@allow_fallback
def masked(x: float) -> float:
    return np.ma.array(0.5, mask=True)


@allow_fallback
def text(x: float) -> float:
    return np.where(x > 1, "0.5", "0.25")


@every_engine
@pytest.mark.parametrize("fn, error", [
    (fraction, NotIntegralError), (maybe_fraction, NotIntegralError), (masked, TypeError), (text, TypeError),
], ids=lambda x: x.__name__)
def test_the_value_is_held_to_the_declared_type(engine, fn, error):
    exe = flow(fn, name="p").compile(engine)
    for data in ({"x": 2.0}, FRAME):
        with pytest.raises(error, match=f"p/{fn.__name__}"):
            exe.run(data)


@pytest.mark.parametrize("fn", [rate, small], ids=lambda f: f.__name__)
def test_a_kernel_frees_the_array(fn):
    exe = flow(fn, name="p").compile("fused")
    exe.run(FRAME)
    nrt.memsys_enable_stats()
    try:
        before = rtsys.get_allocation_stats()
        exe.run(pl.DataFrame({"x": [0.5] * 1000}))
        after = rtsys.get_allocation_stats()
    finally:
        nrt.memsys_disable_stats()
    made = after.alloc - before.alloc
    assert made >= 1000 and after.free - before.free == made
