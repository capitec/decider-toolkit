import polars as pl
import pytest

from decikit.exceptions import MissingInputError
from decikit.pipeline import flow, missing_as, param

ENGINES = ("interpreted", "stepped", "fused")


def low(income: float = missing_as(0.0)) -> float:
    return income


def high(income: float = missing_as(1000.0)) -> float:
    return income


def seen(income: float | None) -> bool:
    return income is None


def need(income: float) -> float:
    return income


def half(x: float) -> float:
    return x / 2


def scaled(half: float = missing_as(0.0), table: dict = param({"k": 2.0})) -> float:
    return half * table["k"]


@pytest.mark.parametrize("engine", ENGINES)
def test_two_fills_each_reader_gets_its_own_frame(engine):
    out = flow(low, high).compile(engine).run(pl.DataFrame({"income": [None, 500.0]}))
    assert out["low"].to_list() == [0.0, 500.0]
    assert out["high"].to_list() == [1000.0, 500.0]


@pytest.mark.parametrize("engine", ENGINES)
def test_two_fills_each_reader_gets_its_own_record(engine):
    out = flow(low, high).compile(engine).run({"income": None})
    assert (out["low"], out["high"]) == (0.0, 1000.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_optional_reader_then_fill_frame(engine):
    out = flow(seen, high).compile(engine).run(pl.DataFrame({"income": [None, 500.0]}))
    assert out["seen"].to_list() == [True, False]
    assert out["high"].to_list() == [1000.0, 500.0]


@pytest.mark.parametrize("engine", ENGINES)
def test_optional_reader_then_fill_record(engine):
    out = flow(seen, high).compile(engine).run({"income": None})
    assert (out["seen"], out["high"]) == (True, 1000.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_fill_then_required_reader_still_refuses_nulls(engine):
    with pytest.raises(MissingInputError):
        flow(high, need).compile(engine).run(pl.DataFrame({"income": [None, 500.0]}))


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_fill_on_a_value_made_in_a_kernel_that_splits_at_launch(engine):
    # The dict param only meets numba when the fused kernel launches, so it runs its calls one by one.
    out = flow(half, scaled).compile(engine).run(pl.DataFrame({"x": [1.0, 4.0]}))
    assert out["scaled"].to_list() == [1.0, 4.0]
