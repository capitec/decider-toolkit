"""`str(x)`, `repr(x)` and f-strings give Python's text in every engine: a kernel writes ints and bools, no other type."""
import warnings
from typing import TypedDict

import numpy as np
import polars as pl
import pytest
from numba import njit

from decikit.exceptions import FallbackWarning, StrictCompileError
from decikit.pipeline import param
from decikit.pipeline._engine import Engine
from decikit.pipeline.steps import flow, helper
from decikit.types import Columnar, Currency, Decimal, Text

ENGINES = ("interpreted", "stepped", "fused", "polars")
INT64 = np.iinfo(np.int64)
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class Item(TypedDict):
    price: float
    qty: int


def digits(x: float) -> int:
    return len(str(x))


def in_an_f_string(x: float) -> bool:
    return f"x={x}" == "x=2.5"


def by_repr(x: float) -> bool:
    return repr(x) == "2.5"


def by_keyword(x: float) -> bool:
    return str(object=x) == "2.5"


def by_star(x: float) -> bool:
    return str(*(x,)) == "2.5"


def by_another_name(x: float) -> bool:
    text = str
    return text(x) == "2.5"


def in_a_comprehension(x: float) -> bool:
    return ",".join([str(v) for v in [x, 1.0]]) == "2.5,1.0"


def in_an_inner_function(x: float) -> bool:
    def text(v):
        return str(v)

    return text(x) == "2.5"


def in_a_lambda_numba_calls(x: float) -> int:
    n = 0
    for size in map(lambda v: len(str(v)), [x, 1.25]):
        n += size
    return n


def as_an_argument(x: float) -> int:
    n = 0
    for text in map(str, [x, 1.25]):
        n += len(text)
    return n


def of_a_param(x: float, cap: float = param(0.5)) -> bool:
    return str(cap) == "0.5"


def of_a_tuple(k: int) -> bool:
    return str((k, 1)) == "(3, 1)"


def of_a_string(k: int) -> bool:
    return repr("it's") == '"it\'s"'


def of_a_currency(amount: Currency) -> bool:
    return str(amount) == "2.5000"


def of_a_decimal(rate: Decimal[18, 2]) -> bool:
    return f"{rate}" == "2.50"


def of_a_text(employer: Text) -> bool:
    return f"{employer}" == "Text('GOV')"


def of_a_null_float(gap: float | None) -> bool:
    return str(gap) == "None"


def of_a_field(items: Columnar[Item]) -> int:
    return len(str(items.price[0]))


@helper(signatures=[((float,), int)])
def size(x):
    return len(f"{x}")


def in_a_helper(x: float) -> int:
    return size(x)


RECORD = {"x": 2.5, "k": 3, "amount": "2.5", "rate": "2.5", "employer": "GOV", "gap": None,
          "items": [{"price": 2.5, "qty": 3}]}
WANT = {f.__name__: want for f, want in [
    (digits, 3), (in_an_f_string, True), (by_repr, True), (by_keyword, True), (by_star, True), (by_another_name, True),
    (in_a_comprehension, True), (in_an_inner_function, True), (in_a_lambda_numba_calls, 7), (as_an_argument, 7),
    (of_a_param, True), (of_a_tuple, True), (of_a_string, True), (of_a_currency, True), (of_a_decimal, True),
    (of_a_text, True), (of_a_null_float, True), (of_a_field, 3), (in_a_helper, 3)]}
STEPS = [globals()[name] for name in WANT]


def _run(exe, engine, frame):
    return exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_the_text_of_a_value_is_pythons_in_every_engine(engine):
    exe = flow(*STEPS, name="p").compile(engine)
    record = exe.run(RECORD)
    assert {name: record[name] for name in WANT} == WANT
    frame = pl.DataFrame([RECORD, RECORD], schema_overrides={"gap": pl.Float64}).with_columns(
        pl.col("amount").cast(pl.Decimal(18, 4)), pl.col("rate").cast(pl.Decimal(18, 2)))
    assert _run(exe, engine, frame).select(list(WANT)).to_dicts() == [WANT, WANT]


def of_an_optional_int(k: int | None) -> bool:
    return f"{k}" in ("None", "3")


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_null_int_is_written_as_none_in_every_engine(engine):
    exe = flow(of_an_optional_int, name="p").compile(engine)
    assert [exe.run({"k": k})["of_an_optional_int"] for k in (None, 3, 4)] == [True, True, False]
    assert _run(exe, engine, pl.DataFrame({"k": [None, 3, 4]}))["of_an_optional_int"].to_list() == [True, True, False]


def test_a_compiled_engine_names_the_type_it_cannot_write():
    exe = flow(digits, name="p").compile("fused")
    with pytest.warns(FallbackWarning, match="do not write a float64 as Python does"):
        exe.run({"x": 2.5})
    with pytest.raises(StrictCompileError, match="do not write a float64 as Python does"):
        Engine.resolve("fused")(strict_compile=True).bind(flow(digits, name="p")).run({"x": 2.5})


def reads_back(k: int) -> bool:
    text, n = str(k), 0
    for c in text:
        n = n if c == "-" else n * 10 + ord(c) - 48
    return n == abs(k) and (text[0] == "-") == (k < 0) and text == f"{k}" and text == repr(k)


def width(k: int) -> int:
    return len(str(k))


def flag(k: int) -> bool:
    return str(k > 0) == "True"


@pytest.mark.parametrize("engine", ENGINES)
def test_the_digits_of_every_size_of_int_are_exact_and_stay_compiled(engine):
    values = [v for p in range(19) for d in (-1, 0, 1) for v in (10**p + d, -(10**p) - d)]
    values += [INT64.max, INT64.min + 1, 0, 123_000_000_045]
    exe = flow(reads_back, width, flag, name="p").compile(engine)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FallbackWarning)
        out = _run(exe, engine, pl.DataFrame({"k": values}))
    assert out["width"].to_list() == [len(str(v)) for v in values]
    assert all(out["reads_back"])
    assert out["flag"].to_list() == [v > 0 for v in values]


def test_the_smallest_and_the_unsigned_ints_are_written_in_full():
    @njit
    def text(k):
        return str(k), repr(k), f"{k}"

    for k in (np.int64(INT64.min), np.uint64(2**64 - 1), np.int8(-128), np.uint8(255)):
        assert text(k) == (str(k),) * 3


def checked(x: float) -> float:
    if x < 0:
        raise ValueError(f"{x} is negative")
    return x * 2


@pytest.mark.parametrize("engine", ENGINES)
def test_a_step_that_writes_a_float_only_to_raise_stays_compiled(engine):
    exe = flow(checked, name="p").compile(engine)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FallbackWarning)
        assert exe.run({"x": 2.5})["checked"] == 5.0
        with pytest.raises(ValueError, match="is negative"):
            exe.run({"x": -2.5})


@njit
def users_own(x):
    return len(str(x))


def calls_users_own(x: float) -> int:
    return users_own(x)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_users_own_njit_function_still_compiles_and_agrees_in_every_engine(engine):
    assert flow(calls_users_own, name="p").compile(engine).run({"x": 2.5})["calls_users_own"] == users_own(2.5)
