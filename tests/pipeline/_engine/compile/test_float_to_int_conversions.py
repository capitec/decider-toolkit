"""`int`, `round`, `math.floor/ceil/trunc` of a float inside kernels raise instead of returning INT64_MIN."""
import math

import polars as pl
import pytest

from decikit.pipeline.steps import flow
from decikit.pipeline._engine import Engine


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
