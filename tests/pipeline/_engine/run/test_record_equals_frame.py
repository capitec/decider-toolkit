"""A record answers what the same row of a frame answers, whether or not a frame step runs beside it."""
import datetime as dt
from decimal import Decimal as D
from typing import NotRequired, TypedDict

import polars as pl
import pytest

from decikit.pipeline.steps import allow_fallback, flow, frame_step
from decikit.types.decimal import Currency

ENGINES = ("interpreted", "stepped", "fused", "polars")
OFFSET = dt.timezone(dt.timedelta(hours=2))


class Offer(TypedDict):
    amount: float
    note: NotRequired[str]


def doubled(amount: Currency) -> Currency:
    return amount * 2


def hour(at: dt.datetime) -> int:
    return at.hour


@allow_fallback
def keys(offer: Offer) -> str:
    return ",".join(sorted(offer))


def maybe(score: float | None) -> float | None:
    return None if score is None else score + 1


@frame_step(reads={"n": int}, writes={"rank": int})
def ranked(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(rank=pl.col("n") * 2)


@frame_step(reads={"amount": Currency}, writes={"amount": Currency})
def raised(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("amount") + 1)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("beside", [(), (ranked,)], ids=["row steps", "a frame step"])
@pytest.mark.parametrize("fn, column, value", [
    (doubled, "amount", D("12345678901234.5678")), (doubled, "amount", 1.5), (doubled, "amount", "20.10"),
    (hour, "at", dt.datetime(2024, 1, 1, 9)), (hour, "at", dt.datetime(2024, 1, 1, 9, tzinfo=dt.timezone.utc)),
    (maybe, "score", None), (maybe, "score", 2),
], ids=lambda x: getattr(x, "__name__", repr(x)))
def test_a_record_is_the_row_of_a_frame(engine, beside, fn, column, value):
    exe = flow(*beside, fn, name="p").compile(engine)
    row = {"n": 3, column: value}
    want = exe.run(pl.DataFrame({k: [v] * 2 for k, v in row.items()}))[fn.__name__][1]
    got = exe.run(row)
    assert got[fn.__name__] == want
    assert got[column] == value and got["n"] == 3   # an input nothing wrote over comes back as it was given


@pytest.mark.parametrize("engine", ENGINES)
def test_an_amount_a_frame_step_writes_over_is_the_new_one(engine):
    got = flow(raised, doubled, name="p").compile(engine).run({"amount": "1.5"})
    assert (got["amount"], got["doubled"]) == (D("2.5"), D(5)) and isinstance(got["amount"], Currency)


@pytest.mark.parametrize("engine", ENGINES)
def test_an_offset_beside_a_frame_step_is_read_in_utc_as_a_frame_reads_it(engine):
    at = dt.datetime(2024, 1, 1, 9, tzinfo=OFFSET)
    assert flow(hour, name="p").compile(engine).run({"at": at})["hour"] == 9
    exe = flow(ranked, hour, name="p").compile(engine)
    assert exe.run({"n": 1, "at": at})["hour"] == exe.run(pl.DataFrame({"n": [1], "at": [at]}))["hour"][0] == 7


@pytest.mark.parametrize("engine", ENGINES)
def test_a_key_an_item_leaves_out_stays_out_beside_a_frame_step(engine):
    exe = flow(ranked, keys, name="p").compile(engine)
    assert exe.run({"n": 1, "offer": {"amount": 1.0}})["keys"] == "amount"
    frame = pl.DataFrame({"n": [1, 1], "offer": [{"amount": 1.0, "note": None}, {"amount": 1.0, "note": "a"}]})
    assert exe.run(frame)["keys"].to_list() == ["amount", "amount,note"]


def four() -> int:
    return 4


@pytest.mark.parametrize("engine", ENGINES)
def test_an_empty_record_is_one_row_to_a_frame_step(engine):
    exe = flow(four, frame_step(lambda df: df.with_columns(rank=pl.col("four") * df.height), name="ranked",
                                reads={"four": int}, writes={"rank": int})).compile(engine)
    assert exe.run({}) == {"rank": 4}
