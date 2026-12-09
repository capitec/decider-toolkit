"""A step reading a global datetime64 array binds and runs in every engine (compiled ones fall back)."""
import numpy as np
import polars as pl
import pytest

from decikit.pipeline.steps import flow
from decikit.pipeline._engine import Engine
from decikit.pipeline._engine.compile import fingerprint

HOLIDAYS = np.array(["2026-01-01", "2026-12-25"], dtype="datetime64[D]")


def holiday_count_plus(x: float) -> float:
    return x + HOLIDAYS.shape[0]


def test_the_array_is_keyed_by_its_bytes():
    key = fingerprint(holiday_count_plus)
    HOLIDAYS[1] = np.datetime64("2026-12-26")
    try:
        assert fingerprint(holiday_count_plus) != key
    finally:
        HOLIDAYS[1] = np.datetime64("2026-12-25")


@pytest.mark.parametrize("mode", ["interpreted", "stepped", "fused"])
@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
def test_a_step_reading_it_runs(mode):
    out = Engine.resolve(mode)().bind(flow(holiday_count_plus)).run(pl.DataFrame({"x": [1.0, 2.0]}))
    assert out["holiday_count_plus"].to_list() == [3.0, 4.0]
