import polars as pl
import pytest

from decikit.exceptions import MissingInputError
from decikit.pipeline import flow, missing_as, param
from decikit.pipeline.steps import frame_step

ENGINES = ("interpreted", "stepped", "fused")


def low(income: float = missing_as(0.0)) -> float:
    return income


def high(income: float = missing_as(1000.0)) -> float:
    return income


def seen(income: float | None) -> bool:
    return income is None


def need(income: float) -> float:
    return income


def made(x: int) -> int:
    return x + 1


def as_int(made: int) -> int:
    return made


def squared(made: float) -> float:
    return made * made


def tag(df):
    return df.with_columns(pl.lit(1).alias("t"))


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


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("readers", [(as_int, squared), (squared, as_int)], ids=["int_first", "float_first"])
@pytest.mark.parametrize("between", [(), (frame_step(tag, reads=["x"], writes={"t": pl.Int32}),)],
                         ids=["one_kernel", "made_in_another_kernel"])
def test_an_int_read_as_int_and_as_float_each_reader_gets_its_own_type(engine, readers, between):
    # 2**53 + 3 is not a float64, and its square overflows an int64.
    exe = flow(made, *between, *readers).compile(engine)
    for out in (exe.run({"x": 2**53 + 2}), exe.run(pl.DataFrame({"x": [2**53 + 2]})).row(0, named=True)):
        assert out["as_int"] == 2**53 + 3
        assert out["squared"] == pytest.approx(float(2**53 + 3) ** 2)
