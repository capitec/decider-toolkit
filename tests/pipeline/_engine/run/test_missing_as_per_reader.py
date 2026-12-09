import polars as pl
import pytest

from decikit.exceptions import MissingInputError
from decikit.pipeline import flow, missing_as

ENGINES = ("interpreted", "stepped", "fused")


def low(income: float = missing_as(0.0)) -> float:
    return income


def high(income: float = missing_as(1000.0)) -> float:
    return income


def seen(income: float | None) -> bool:
    return income is None


def need(income: float) -> float:
    return income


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
