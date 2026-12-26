"""One value for one declared type has one answer, whichever way it reaches a step and whatever engine runs it."""
from __future__ import annotations

import ast
import datetime as dt
import math
from decimal import Decimal as D
from typing import TypedDict

import polars as pl
import pytest

from decikit.exceptions import NotIntegralError
from decikit.pipeline.steps import allow_fallback, each, flow, frame_step
from decikit.types import Columnar, Struct, Text
from decikit.types.decimal import Currency

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
ENGINES = ("interpreted", "stepped", "fused", "polars")
DAY, MIDNIGHT, NINE = dt.date(2024, 1, 1), dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 1, 9)
BIG = 2**63

# (declared, value, what the step gets or the error)
RULES = [
    (float, 3, 3.0), (float, True, 1.0), (float, D("1.5"), 1.5), (float, 2**53 + 1, float(2**53)), (float, "1.5", TypeError),
    (int, 7.0, 7), (int, True, 1), (int, D("7"), 7), (int, 7.5, NotIntegralError), (int, D("7.5"), NotIntegralError),
    (int, math.nan, NotIntegralError), (int, "7", TypeError), (int, BIG, OverflowError), (int, 1e19, OverflowError),
    (int, DAY, TypeError),
    (bool, 2, True), (bool, 0.5, True), (bool, 0, False), (bool, D("1.5"), True), (bool, "False", TypeError),
    (str, "71", "71"), (str, 71, TypeError), (str, True, TypeError), (str, b"ab", TypeError), (str, DAY, TypeError),
    (Text, 71, TypeError),
    (dt.date, MIDNIGHT, DAY), (dt.date, NINE, TypeError), (dt.date, "2024-01-01", TypeError), (dt.date, 5, TypeError),
    (dt.datetime, DAY, MIDNIGHT), (dt.time, "10:00", TypeError), (dt.timedelta, 1, TypeError),
    (Currency, 3, D(3)), (Currency, 1.5, D("1.5")), (Currency, 1.00005, D("1.0001")), (Currency, "1.5", D("1.5")),
    (Currency, D("1.50005"), D("1.5000")), (Currency, True, TypeError), (Currency, math.nan, TypeError),
    (Currency, 10**15, OverflowError),
]
# What a step's author writes and data cannot: a step returns an amount as an amount.
AMOUNT_ONLY = [(Currency, x) for x in (1.5, 1.00005, "1.5", D("1.50005"))]
# A kernel's int arithmetic wraps at int64, and it says of any float past it that it is not whole.
IN_A_KERNEL = {BIG: -BIG, 1e19: NotIntegralError, 10**15: D("-844674407370955.1616")}


class Amount(TypedDict):
    x: float


class Count(TypedDict):
    x: int


class Flag(TypedDict):
    x: bool


ITEMS = {float: Amount, int: Count, bool: Flag}


def reader(declared, reads=None):
    def got(x):
        return x.text if isinstance(x, Text) else x

    def field(s):
        return s["x"]

    def first(s):
        return s.x[0]

    fn = {None: got, Struct: field, Columnar: first}[reads]
    returned = str if declared is Text else declared
    fn.__name__ = "got"
    fn.__annotations__ = {"x" if reads is None else "s": declared if reads is None else reads[ITEMS[declared]], "return": returned}
    return allow_fallback(fn)


@frame_step(reads={"k": float}, writes={"z": float})
def beside(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(z=pl.lit(1.0))


def column(value, n=2):
    return pl.Series("x", [value] * n)


def items(value, n):
    return pl.DataFrame({"items": [column(value, n).to_frame().to_struct()] * 2})


def frame_column(declared, value, engine):
    return flow(reader(declared), name="p").compile(engine).run(column(value).to_frame())["got"][1]


def record(declared, value, engine):
    return flow(reader(declared), name="p").compile(engine).run({"x": value})["got"]


def record_beside_a_frame_step(declared, value, engine):
    return flow(beside, reader(declared), name="p").compile(engine).run({"x": value, "k": 1.0})["got"]


def _each(declared, engine):
    return flow(each("items", flow(reader(declared), name="item"), name="items"), name="p").compile(engine)


def item_of_a_record(declared, value, engine):
    return _each(declared, engine).run({"items": [{"x": value}] * 2})["items"][1]["got"]


def item_under_the_size_switch(declared, value, engine):
    return _each(declared, engine).run(items(value, 511))["items"][1][5]["got"]


def item_past_the_size_switch(declared, value, engine):
    return _each(declared, engine).run(items(value, 512))["items"][1][5]["got"]


def frame_step_result(declared, value, engine):
    @frame_step(reads={"k": float}, writes={"x": declared})
    def make(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(column(value, df.height))

    return flow(make, reader(declared), name="p").compile(engine).run(pl.DataFrame({"k": [1.0, 2.0]}))["got"][1]


def python_step_result(declared, value, engine):
    def x(k: list) -> object:   # no kernel takes a list, so the body runs in Python
        return value

    x.__annotations__["return"] = declared
    return flow(allow_fallback(x), name="p").compile(engine).run(pl.DataFrame({"k": [[1.0], [2.0]]}))["x"][1]


def step_result(declared, value, engine):
    def x(k: float) -> object:
        return value

    x.__annotations__["return"] = declared
    return flow(allow_fallback(x), name="p").compile(engine).run(pl.DataFrame({"k": [1.0, 2.0]}))["x"][1]


def struct_of_a_record(declared, value, engine):
    return flow(reader(declared, reads=Struct), name="p").compile(engine).run({"s": {"x": value}})["got"]


def struct_column(declared, value, engine):
    frame = pl.DataFrame({"s": column(value).to_frame().to_struct()})
    return flow(reader(declared, reads=Struct), name="p").compile(engine).run(frame)["got"][1]


def _columnar(declared, value, engine, n):
    frame = pl.DataFrame({"s": [column(value).to_frame().to_struct()] * n})
    return flow(reader(declared, reads=Columnar), name="p").compile(engine).run(frame)["got"][1]


def columnar_under_the_size_switch(declared, value, engine):
    return _columnar(declared, value, engine, 255)


def columnar_past_the_size_switch(declared, value, engine):
    return _columnar(declared, value, engine, 256)


def _in_python(reads, declared, engine):
    # No kernel stores text, so the step runs in Python and says what it was given.
    def got(s) -> str:
        x = s["x"] if reads is Struct else s.x[0]
        return repr(x.item() if hasattr(x, "item") else x)

    got.__annotations__["s"] = reads[ITEMS[declared]]
    exe = flow(allow_fallback(got), name="p").compile(engine)
    return lambda data: ast.literal_eval(exe.run(data)["got"] if isinstance(data, dict) else exe.run(data)["got"][1])


def struct_of_a_record_in_python(declared, value, engine):
    return _in_python(Struct, declared, engine)({"s": {"x": value}})


def struct_column_in_python(declared, value, engine):
    return _in_python(Struct, declared, engine)(pl.DataFrame({"s": column(value).to_frame().to_struct()}))


def columnar_of_a_record_in_python(declared, value, engine):
    return _in_python(Columnar, declared, engine)({"s": [{"x": value}]})


INPUTS = (frame_column, record, record_beside_a_frame_step, item_of_a_record, item_under_the_size_switch,
          item_past_the_size_switch)
FIELDS = (struct_of_a_record, struct_column, columnar_under_the_size_switch, columnar_past_the_size_switch,
          struct_of_a_record_in_python, struct_column_in_python, columnar_of_a_record_in_python)
RESULTS = (frame_step_result, python_step_result, step_result)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("way", (*INPUTS, *FIELDS, *RESULTS), ids=lambda w: w.__name__)
def test_every_way_in_follows_the_same_rules(way, engine):
    wrong = []
    for declared, value, want in RULES:
        if way in FIELDS and declared not in ITEMS or engine == "polars" and declared is dt.timedelta:
            continue   # the polars engine has no column type for a timedelta a step returns
        if way in RESULTS and (declared, value) in AMOUNT_ONLY[:4 if way is not frame_step_result else 3]:
            want = TypeError
        if way is step_result and engine != "interpreted" and type(value) in (int, float):
            want = IN_A_KERNEL.get(value, want)
        try:
            got = way(declared, value, engine)
        except Exception as e:
            got = e
        ok = isinstance(got, want) if isinstance(want, type) else got == want and not isinstance(got, Exception)
        if way in FIELDS and not isinstance(want, type):
            ok = ok and type(got) is type(want)   # a step's body tells 2 from True and 3 from 3.0
        if not ok:
            wrong.append(f"{declared} <- {value!r}: wanted {want!r}, got {got!r}")
    assert not wrong, "\n".join(wrong)
