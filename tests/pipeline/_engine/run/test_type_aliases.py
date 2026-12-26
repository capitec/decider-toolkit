"""A `type X = ...` alias or a `NewType` is the type it names, on every engine."""
from typing import NewType, TypedDict

import polars as pl
import pytest

from decikit.exceptions import NotIntegralError
from decikit.pipeline import param
from decikit.pipeline.steps import branch, flow, frame_step, step
from decikit.types import Currency, Text

ENGINES = ("interpreted", "stepped", "fused", "polars")

type Flag = bool
type Whole = int
type Money = Currency
type MaybeRate = float | None
type Name = Text
type Pair = tuple[Whole, Flag]
Score = NewType("Score", int)


class Line(TypedDict):
    n: Score


def big(x: float) -> Flag:
    return x > 2.0


def high(x: float) -> float:
    return 1.0


def low(x: float) -> float:
    return 0.0


def whole(n: float) -> Whole:
    return n


def score(n: float) -> Score:
    return n


def fee(price: Money, rate: MaybeRate) -> Money:
    return price if rate is None else price * 2


def known(rate: MaybeRate | None) -> Flag:
    return rate is not None


def is_web(channel: Name | None) -> Flag:
    return channel is not None and channel.startswith("w")


@step(outputs=("n_out", "flag_out"))
def pair(n: Whole, on: Flag) -> Pair:
    return n + 1, not on


def lines(n: Whole) -> list[Line]:
    return [{"n": n}]


def capped(n: Whole, cap: Whole = param(2)) -> Whole:
    return min(n, cap)


@frame_step(reads={"n": Whole}, writes={"twice": Whole, "fine": Flag})
def double(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(twice=pl.col("n") * 2, fine=pl.lit(True))


def on_every_engine(pipeline, record, output):
    frame = pl.DataFrame([record, record])
    seen = []
    for engine in ENGINES:
        exe = pipeline.compile(engine)
        out = exe.run(frame)
        seen += [(out.schema[output], out[output].to_list()[0]), (out.schema[output], exe.run(record)[output])]
    assert all(s == seen[0] and type(s[1]) is type(seen[0][1]) for s in seen), seen
    return seen[0][1]


@pytest.mark.parametrize("x, taken", [(3.0, 1.0), (1.0, 0.0)])
def test_a_branch_on_an_alias_of_bool_takes_the_arm_its_condition_names(x, taken):
    chosen = branch(big, step(high, output="r"), step(low, output="r"), modifies=["r"], name="b")
    assert on_every_engine(flow(chosen, name="p"), {"x": x}, "r") == taken


@pytest.mark.parametrize("fn", [whole, score])
def test_an_alias_of_int_refuses_a_fraction(fn):
    pipeline = flow(fn, name="p")
    assert on_every_engine(pipeline, {"n": 2.0}, fn.__name__) == 2
    for engine in ENGINES:
        with pytest.raises(NotIntegralError):
            pipeline.compile(engine).run({"n": 2.5})


@pytest.mark.parametrize("fn, record, value", [
    (fee, {"price": Currency("1.10"), "rate": 1.0}, Currency("2.20")),
    (known, {"rate": None}, False),
    (known, {"rate": 0.5}, True),
    (is_web, {"channel": "web"}, True),
    (is_web, {"channel": None}, False),
    (capped, {"n": 7}, 2),
    (lines, {"n": 7}, [{"n": 7}]),
])
def test_an_alias_reads_and_writes_as_the_type_it_names(fn, record, value):
    pipeline = flow(fn, name="p")
    for engine in ENGINES:
        got = pipeline.compile(engine).run(record)[fn.__name__]
        assert (got, type(got)) == (value, type(value)), engine


def test_an_alias_of_a_tuple_types_several_outputs():
    assert on_every_engine(flow(pair, name="p"), {"n": 1, "on": True}, "flag_out") is False


def test_a_frame_step_may_declare_an_alias():
    assert on_every_engine(flow(double, name="p"), {"n": 4}, "twice") == 8
