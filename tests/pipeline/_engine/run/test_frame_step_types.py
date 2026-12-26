"""A frame step's columns have the types it declares, on every engine: a frame and a record, with nulls and without."""
import datetime as dt
import re
from decimal import Decimal as D
from typing import Annotated, Iterable, Sequence, TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.exceptions import DecikitError, NotIntegralError
from decikit.lab.testing import assert_equivalent
from decikit.pipeline import allow_fallback, branch, flow, frame_step, loop, step
from decikit.types import Currency, Decimal, Struct

ENGINES = ("interpreted", "stepped", "fused", "polars")
SCHEMA = {"n": pl.Int64}


class Account(TypedDict):
    opened: dt.date


@pytest.fixture(params=ENGINES)
def engine(request):
    return request.param


def returning(declared, value, reads=("n",)):
    """A frame step declaring `out` as `declared` and returning `value` for it."""
    return frame_step(lambda df: df.with_columns(out=value), name="load", reads=dict.fromkeys(reads, int), writes={"out": declared})


def outputs(steps, engine, n):
    """The `out` column over a frame, checked against each of its rows run as a record."""
    exe = flow(*steps, name="p").compile(engine)
    out = exe.run(pl.DataFrame({"n": n}, schema=SCHEMA))["out"]
    if engine != "polars":   # a record has no rows to take a column's dtype from
        assert [exe.run({"n": x})["out"] for x in n] == out.to_list()
    return out


N = pl.col("n")
TWO, FOUR = pl.Decimal(10, 2), pl.Decimal(38, 4)


@pytest.mark.parametrize("declared, value, want, dtype", [
    (float, N, [0.0, 1.0], pl.Float64), (float, N.cast(pl.Float32) / 2, [0.0, 0.5], pl.Float64),
    (int, N * 2.0, [0, 2], pl.Int64), (int, N.cast(pl.UInt8), [0, 1], pl.Int64), (int, N == 1, [0, 1], pl.Int64),
    (bool, N, [False, True], pl.Boolean),
    (str, N.cast(pl.String).cast(pl.Categorical), ["0", "1"], None), (str | None, pl.lit(None), [None, None], pl.String),
    (float, pl.lit(None), [None, None], pl.Float64), (float, pl.when(N == 1).then(N), [None, 1.0], pl.Float64),
    (dt.date | None, pl.lit(None), [None, None], pl.Date),
    (Currency, (N * D("1.25")).cast(TWO), [D(0), D("1.25")], FOUR), (Currency, N, [D(0), D(1)], FOUR),
    (Currency | None, pl.when(N == 1).then(pl.lit(D("2.5"), TWO)), [None, D("2.5")], FOUR),
    (Decimal[10, 2], pl.lit(D("1.50"), pl.Decimal(20, 6)), [D("1.5")] * 2, pl.Decimal(38, 2)),
    (list[float], pl.concat_list(N, N), [[0, 0], [1, 1]], None), (list, pl.lit([], pl.List(pl.Null)), [[], []], None),
    (list[float], pl.lit([], pl.List(pl.Null)), [[], []], pl.List(pl.Float64)),
    (list[Account], pl.lit([], pl.List(pl.Null)), [[], []], pl.List(pl.Struct({"opened": pl.Date}))),
], ids=str)
def test_a_returned_column_is_stored_at_its_declared_type(engine, declared, value, want, dtype):
    out = outputs([returning(declared, value)], engine, [0, 1])
    assert out.to_list() == want and dtype in (None, out.dtype)


BIG = 2 ** 60 + 1   # a float64 has no such number


@pytest.mark.parametrize("nulls", [False, True], ids=["no null", "null"])
@pytest.mark.parametrize("returned, value", [(pl.Int8, 1), (pl.UInt32, 1), (pl.UInt64, BIG), (pl.Int128, BIG), (pl.Float64, 1.0),
                                             (pl.Decimal(38, 0), BIG)], ids=str)
@pytest.mark.parametrize("declared, base", [(int | None, int), (int, int), (bool | None, bool), (bool, bool),
                                            (np.int32 | None, int), (Annotated[int | None, "a count"], int)], ids=str)
def test_an_int_or_a_bool_that_may_be_null_does_not_become_a_float(engine, declared, base, returned, value, nulls):
    @allow_fallback
    def text(out: base | None) -> str:
        return f"{out}"

    want = 1 if base is bool else int(value)
    column = pl.lit(want).cast(returned)
    load = returning(declared, pl.when(N == 1).then(column) if nulls else column)
    exe = flow(load, text, name="p").emit("out").compile(engine)
    want = [None if nulls else base(want), base(want)]
    out = exe.run(pl.DataFrame({"n": [0, 1]}))
    records = [exe.run({"n": n}) for n in (0, 1)]
    assert out["out"].dtype == (pl.Int64 if base is int else pl.Boolean)
    # `1.0 == 1`, so the Python type is compared too.
    for got in (out["out"].to_list(), [r["out"] for r in records]):
        assert [(type(x), x) for x in got] == [(type(x), x) for x in want]
    assert out["text"].to_list() == [r["text"] for r in records] == [str(x) for x in want]


@pytest.mark.parametrize("declared, value, error, said", [
    (float, pl.lit("0071"), TypeError, "float but got str '0071'"), (bool, pl.lit("False"), TypeError, "bool but got str 'False'"),
    (int, pl.lit("7"), TypeError, "int but got str '7'"), (int, pl.lit(7.9), NotIntegralError, "int but got float 7.9: a float must be"),
    (int | None, pl.lit(7.9), NotIntegralError, "int but got float 7.9: "),
    (int | None, pl.lit(float("nan")), NotIntegralError, "int but got float nan: "),
    (int, pl.lit(2**63, pl.UInt64), OverflowError, "int but got int 9223372036854775808, which does not fit an int64"),
    (int, pl.lit(dt.date(2026, 1, 1)), TypeError, r"int but got datetime.date\(2026, 1, 1\)"),
    (Currency, pl.lit(1.5), TypeError, "Currency but got float 1.5"), (Currency, pl.lit("1.5"), TypeError, "Currency but got str '1.5'"),
    (Currency, pl.lit(True), TypeError, "Currency but got bool True"),
    (Currency, pl.lit(10**15), OverflowError, "Currency but got int 1000000000000000, which does not fit an int64"),
    (str, pl.lit(71), TypeError, "str but got int 71"), (str, pl.lit(D("1.5")), TypeError, "str but got Decimal"),
    (dt.date, pl.lit("2026-01-01"), TypeError, "date but got str '2026-01-01'"),
], ids=str)
def test_a_returned_value_its_declared_type_cannot_hold_is_refused(engine, declared, value, error, said):
    exe = flow(returning(declared, value), name="p").compile(engine)
    for data, row in ((pl.DataFrame({"n": [1, 2]}), r" \(row 0\)"), ({"n": 1}, "")):
        with pytest.raises((error, DecikitError), match=f"^frame step p/load column 'out'{row} is declared {said}") as e:
            exe.run(data)
        assert issubclass(e.type, error)


@pytest.mark.parametrize("declared, value, said", [
    (dict, pl.concat_list(N), r"as dict but returned List\(Int64\)"), (list[float], pl.lit("a"), r"as list\[float\] but returned String"),
], ids=str)
def test_a_returned_column_of_another_shape_is_refused(engine, declared, value, said):
    exe = flow(returning(declared, value), name="p").compile(engine)
    for data in (pl.DataFrame({"n": [1, 2]}), {"n": 1}):
        with pytest.raises((TypeError, DecikitError), match=f"frame step p/load declares 'out' {said}"):
            exe.run(data)


def test_a_midnight_and_a_number_a_frame_step_returns_have_the_declared_type(engine):
    assert outputs([returning(dt.date, pl.lit(dt.datetime(2026, 1, 1)))], engine, [0, 1]).to_list() == [dt.date(2026, 1, 1)] * 2
    assert outputs([returning(bool, N / 2)], engine, [0, 1]).to_list() == [False, True]


@pytest.mark.parametrize("declared, write", [(Sequence[int], "list[int]"), (Iterable[int] | None, "list[int] | None"),
                                             (tuple[Account, ...], "list[Account]"), (Sequence, "list")], ids=str)
def test_a_list_declared_as_another_sequence_is_refused_with_the_type_to_write(engine, declared, write):
    column = pl.concat_list(N) if "Account" not in write else pl.lit([], pl.List(pl.Struct({"opened": pl.Datetime})))
    with pytest.raises(TypeError, match=rf"^frame step p/load declares 'out' as .* but returned List\(.*; write {re.escape(write)}$"):
        outputs([returning(declared, column)], engine, [0, 1])


@pytest.mark.parametrize("kept", [N.cast(pl.Float32), N], ids=["Float32", "Int64"])
def test_a_branch_and_a_loop_keep_the_fractions_written_over_a_frame_steps_column(engine, kept):
    def small(n: int) -> bool:
        return n < 1

    @step(output="out")
    def quarter(out: float) -> float:
        return out * 0.25

    def owing(out: float) -> bool:
        return out > 0.5

    @step(output="note")
    def note() -> int:
        return 1

    load = returning(float, kept)
    assert outputs([load, branch(small, note, quarter, modifies=["out"], name="b")], engine, [0, 3]).to_list() == [0.0, 0.75]
    assert outputs([load, loop(owing, quarter, carries=["out"], max_iterations=9, name="l")], engine, [0, 3]).to_list() == [0.0, 0.1875]


# ---- columns of nulls

@pytest.mark.parametrize("data", [{"hits": None}, pl.DataFrame({"hits": [None]}), pl.DataFrame({"hits": [None]}, schema={"hits": pl.Int64})],
                         ids=["record", "Null frame", "Int64 frame"])
def test_a_null_a_frame_step_reads_has_the_type_it_declares(engine, data):
    @frame_step(reads={"hits": int}, writes={"filled": int, "double": int, "dtype": str})
    def counts(df):
        return df.with_columns(filled=pl.col("hits").fill_null(0), double=pl.col("hits") * 2, dtype=pl.lit(str(df.schema["hits"])))

    out = flow(counts, name="p").run(data, engine=engine)
    row = out if isinstance(out, dict) else out.row(0, named=True)
    assert (row["filled"], row["double"], row["dtype"]) == (0, None, "Int64")


@pytest.mark.parametrize("data", [{"code": None}, pl.DataFrame({"code": [None]})], ids=["record", "frame"])
def test_a_frame_step_sees_nulls_at_the_type_a_later_step_declares(engine, data):
    look = frame_step(lambda df: df.with_columns(dtype=pl.lit(str(df.schema["code"]))), name="look", reads=["code"], writes={"dtype": str})

    def missing(code: str | None) -> bool:
        return code is None

    out = flow(look, missing, name="p").run(data, engine=engine)
    row = out if isinstance(out, dict) else out.row(0, named=True)
    assert (row["dtype"], row["missing"]) == ("String", True)


@pytest.mark.parametrize("name, value", [("note", None), ("tags", []), ("who", {"promo": None}), ("items", [{"price": 1.0, "promo": None}])])
def test_a_column_no_step_reads_passes_through_whatever_nulls_it_holds(engine, name, value):
    frame = pl.DataFrame({"n": [2], name: [value]})
    out = flow(returning(float, N), name="p").run(frame, engine=engine)
    assert out["out"].to_list() == [2.0]
    assert out[name].equals(frame[name]) and out.schema[name] == frame.schema[name]
    assert flow(returning(float, N), name="p").run({"n": 2, name: value}, engine=engine)[name] == value


@pytest.mark.parametrize("kind, fn, codes, want", [
    (int, lambda x: x + 1, [1, 2], [2, 3]),
    (str, lambda x: x or "missing", ["a", None], ["a", "missing"]), (str, lambda x: x or "missing", [None, None], ["missing"] * 2),
    (list[float], lambda x: [y * 2 for y in x], [[1.0], [2.5]], [[2.0], [5.0]]),
    (Account, lambda x: x, [{"opened": dt.date(2020, 1, 1)}, None], [{"opened": dt.date(2020, 1, 1)}, None]),
    (Currency, lambda x: x * 2, [D("1.50"), D("2")], [D("3"), D("4")]),
], ids=["int", "str", "all null", "list", "TypedDict", "Currency"])
def test_a_column_rebuilt_from_python_values_has_its_declared_type(engine, kind, fn, codes, want):
    # On no rows, Python values give the column no dtype: the polars engine runs the step on none first.
    @frame_step(reads={"code": kind}, writes={"code": kind})
    def rebuilt(df):
        return df.with_columns(code=pl.Series([fn(x) for x in df["code"]]))

    assert flow(rebuilt, name="p").run(pl.DataFrame({"code": codes}), engine=engine)["code"].to_list() == want


@pytest.mark.parametrize("kind", [Account, Struct[Account]], ids=["TypedDict", "Struct"])
def test_a_record_with_a_date_field_may_be_null_on_every_row(engine, kind):
    def unopened(account: kind | None) -> bool:
        return account is None

    pipeline = flow(unopened, name="p")
    assert pipeline.run({"account": None}, engine=engine)["unopened"] is True
    assert pipeline.run(pl.DataFrame({"account": [None]}), engine=engine)["unopened"].to_list() == [True]


@pytest.mark.parametrize("data", [{"n": 1}, pl.DataFrame({"n": [1, 2]})], ids=["record", "frame"])
def test_a_branch_and_a_loop_take_a_frame_condition_that_is_null_on_every_row(engine, data):
    asked = frame_step(lambda df: df.with_columns(c=pl.lit(None)), name="asked", reads={"n": int}, writes={"c": bool})

    def pick(null_handling):
        yes, no = (step(f, output="o", name=n) for f, n in ((one, "yes"), (two, "no")))
        out = flow(branch(asked, yes, no, modifies=["o"], name="b", null_handling=null_handling), name="p").run(data, engine=engine)
        return out["o"] if isinstance(out, dict) else out["o"].to_list()[0]

    assert (pick("yes"), pick("no")) == (1.0, 2.0)
    with pytest.raises(ValueError, match=r"branch p/b: the condition was null on \d row\(s\), which matches no arm"):
        pick("error")
    again = loop(asked, step(tick, output="n"), carries=["n"], max_iterations=3, name="l")
    out = flow(again, name="p").run(data, engine=engine)["n"]
    assert out == 1 if isinstance(out, int) else out.to_list() == [1, 2]


def one(n: int) -> float:
    return 1.0


def two(n: int) -> float:
    return 2.0


def tick(n: int) -> int:
    return n + 1


# ---- an emitted name a later frame step writes again

@step(output="limit")
def base_limit(income: float) -> float:
    return income * 2


@step(output="limit")
def fee(limit: float) -> float:
    return limit - 100


def capped(most, name="cap"):
    return frame_step(lambda df: df.with_columns(limit=pl.min_horizontal("limit", pl.lit(most))), name=name,
                      reads=["limit"], writes={"limit": float})


def start(*steps):
    return flow(*steps, name="start").emit("limit")


@pytest.mark.parametrize("steps, limits", [
    ([start(base_limit), capped(5000.0)], [2000.0, 5000.0]), ([start(base_limit), fee, capped(5000.0)], [1900.0, 5000.0]),
    ([start(base_limit), capped(5000.0), capped(3000.0, "again")], [2000.0, 3000.0]),
    ([start(base_limit, capped(5000.0)), capped(3000.0, "again")], [2000.0, 3000.0]),
    ([start(base_limit), capped(5000.0), fee], [1900.0, 4900.0]),
], ids=["rewritten", "after another step", "rewritten twice", "emitted after a frame step", "a step after it"])
def test_an_emitted_name_has_the_value_the_last_frame_step_returned(steps, limits):
    out = assert_equivalent(flow(*steps, name="app"), pl.DataFrame({"income": [1000.0, 9000.0]}))
    assert out["limit"].to_list() == limits


def test_an_emitted_amount_is_the_one_the_last_frame_step_returned():
    @step(output="limit")
    def amount(income: float) -> Currency:
        return Currency(int(income))

    @frame_step(reads=["limit"], writes={"limit": Currency})
    def cap_amount(df):
        return df.with_columns(limit=pl.min_horizontal("limit", pl.lit(D(2000), FOUR)))

    pipeline = flow(start(amount), cap_amount, name="app")
    assert assert_equivalent(pipeline, pl.DataFrame({"income": [1000.0, 9000.0]}))["limit"].to_list() == [D(1000), D(2000)]
    record = pipeline.run({"income": 9000.0})["limit"]
    assert type(record) is Currency and record == Currency(2000)
