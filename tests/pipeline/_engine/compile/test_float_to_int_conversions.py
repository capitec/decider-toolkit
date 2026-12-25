"""A float a kernel turns into an int64 raises where it has none: `int`, `round`, `math.floor/ceil/trunc`, money times a rate."""
import math

import polars as pl
import pytest

from decikit.pipeline.steps import flow
from decikit.pipeline._engine import Engine
from decikit.types import Currency


def as_int(x: float) -> int:
    return int(x)


def rounded(x: float) -> int:
    return round(x)


def floored(x: float) -> int:
    return math.floor(x)


def ceiled(x: float) -> int:
    return math.ceil(x)


STEPS = [as_int, rounded, floored, ceiled]


def run(mode, fn, values):
    return Engine.resolve(mode)().bind(flow(fn)).run(pl.DataFrame({"x": values}))[fn.__name__].to_list()


@pytest.mark.parametrize("mode", ["interpreted", "stepped", "fused"])
@pytest.mark.parametrize("fn", STEPS)
def test_nan_raises_value_error(mode, fn):
    with pytest.raises(ValueError, match="cannot convert float NaN to integer"):
        run(mode, fn, [1.0, math.nan])


@pytest.mark.parametrize("mode", ["stepped", "fused"])
@pytest.mark.parametrize("fn", STEPS)
def test_infinity_and_out_of_range_raise_overflow_error(mode, fn):
    with pytest.raises(OverflowError, match="infinity"):
        run(mode, fn, [-math.inf])
    with pytest.raises(OverflowError, match="int64 range"):
        run(mode, fn, [1e300])


@pytest.mark.parametrize("mode", ["interpreted", "stepped", "fused"])
def test_finite_values_convert_like_cpython(mode):
    values = [0.5, 1.5, 2.5, -2.5, 2.7, -2.7, 0.0, -0.0, 1e15 + 0.5]
    for fn in STEPS:
        assert run(mode, fn, values) == [fn(v) for v in values], (mode, fn.__name__)


def times(amount: Currency, rate: float) -> Currency:
    return amount * rate


def rate_times(amount: Currency, rate: float) -> Currency:
    return rate * amount


def over(amount: Currency, rate: float) -> Currency:
    return amount / rate


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
@pytest.mark.parametrize("step, rate, error, says", [
    (times, math.nan, ValueError, "cannot convert float NaN to integer"),
    (rate_times, -math.inf, OverflowError, "cannot convert float infinity to integer"),
    (times, 1e30, OverflowError, "int64"),
    (over, math.nan, ValueError, "cannot convert float NaN to integer"),
    (over, 1e-30, OverflowError, "int64"),
])
def test_money_times_a_rate_with_no_answer_raises(step, rate, error, says, engine):
    exe = flow(step, name="p").compile(engine)
    frame = pl.DataFrame({"amount": ["100", "100"], "rate": [0.5, rate]}).with_columns(pl.col("amount").cast(pl.Decimal(18, 4)))
    with pytest.raises(error, match=says):
        exe.run({"amount": "100", "rate": rate})
    with pytest.raises(error, match=says):
        exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)
    assert exe.run({"amount": "100", "rate": 0.5})[step.__name__] == (200 if step is over else 50)
