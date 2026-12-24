"""Steps over a column of only nulls: a declared type reaches every frame step that reads it, and a null picks no arm."""
from datetime import date
from decimal import Decimal
from typing import TypedDict

import polars as pl
import pytest

from decikit.exceptions import EngineError
from decikit.pipeline import branch, flow, frame_step, loop, step
from decikit.types import Currency, Struct

ENGINES = ("interpreted", "stepped", "fused", "polars")
CODES = {"record": {"code": None}, "frame": pl.DataFrame({"code": [None, None]})}


@pytest.fixture(params=ENGINES)
def engine(request):
    return request.param


@pytest.fixture(params=list(CODES))
def codes(request):
    return CODES[request.param]


class Account(TypedDict):
    opened: date


def _first(out, name):
    return out[name] if isinstance(out, dict) else out[name].to_list()[0]


def _is_str(code: str | None) -> bool:
    return code is None


def _is_int(code: int | None) -> bool:
    return code is None


@frame_step
def anything(df):
    return df.with_columns(seen=pl.lit(1))


def _upper(reads):
    @frame_step(reads=reads, writes={"dtype": pl.String, "upper": pl.String})
    def upper(df):
        return df.with_columns(dtype=pl.lit(str(df.schema["code"])), upper=pl.col("code").str.to_uppercase())
    return upper


@frame_step(reads=["code"], writes={"dtype": pl.String})
def dtype(df):
    return df.with_columns(dtype=pl.lit(str(df.schema["code"])))


@pytest.mark.parametrize("data", [{"n": 1}, pl.DataFrame({"n": [1, 2]})], ids=["record", "frame"])
@pytest.mark.parametrize("writes", [["c"], {"c": pl.Boolean}], ids=["undeclared", "declared"])
def test_a_branch_routes_a_frame_condition_that_is_null_on_every_row(engine, data, writes):
    @frame_step(reads=["n"], writes=writes)
    def unknown(df):
        return df.with_columns(c=pl.lit(None))

    @step(output="o")
    def yes(n: int) -> float:
        return 1.0

    @step(output="o")
    def no(n: int) -> float:
        return 2.0

    def pipeline(null_handling):
        return flow(branch(unknown, yes, no, modifies=["o"], name="b", null_handling=null_handling), name="p")

    assert _first(pipeline("yes").run(data, engine=engine), "o") == 1.0
    assert _first(pipeline("no").run(data, engine=engine), "o") == 2.0
    with pytest.raises(ValueError, match=r"branch p/b: the condition was null on \d row\(s\), which matches no arm"):
        pipeline("error").run(data, engine=engine)


@pytest.mark.parametrize("null", [pl.lit(None), pl.lit(None, dtype=pl.Boolean)], ids=["untyped", "Boolean"])
def test_a_loop_stops_on_a_frame_condition_that_is_null_on_every_row(engine, null):
    @frame_step(reads=["n"], writes={"going": pl.Boolean})
    def going(df):
        return df.with_columns(going=null)

    @step(output="n")
    def tick(n: int) -> int:
        return n + 1

    body = loop(going, tick, carries=["n"], max_iterations=3, name="lp")
    assert flow(body, name="p").run(pl.DataFrame({"n": [0, 5]}), engine=engine)["n"].to_list() == [0, 5]


@pytest.mark.parametrize("later, want", [(_is_str, "String"), (_is_int, "Int64")])
def test_a_frame_step_sees_the_type_a_later_step_declares(engine, codes, later, want):
    out = flow(dtype, later, name="p").run(codes, engine=engine)
    assert (_first(out, "dtype"), _first(out, later.__name__)) == (want, True)


def test_a_text_function_runs_on_nulls_a_later_step_declares_as_text(engine, codes):
    out = flow(_upper(["code"]), _is_str, name="p").run(codes, engine=engine)
    assert _first(out, "upper") is None


@pytest.mark.parametrize("before", [(), (anything,), (anything, dtype.relabel(writes={"dtype": "earlier"}))],
                         ids=["input", "after unknown columns", "after an undeclared read"])
def test_reads_gives_a_column_of_nulls_its_type(engine, codes, before):
    out = flow(*before, _upper({"code": str}), name="p").run(codes, engine=engine)
    assert (_first(out, "dtype"), _first(out, "upper")) == ("String", None)


@pytest.mark.parametrize("typed", [_is_str, _is_int])
def test_after_a_step_of_unknown_columns_every_engine_shows_the_same_type(engine, typed):
    # What such a step returns is what it returns: a row step reading it later does not type it for the others.
    out = flow(anything, typed, dtype, name="p").run(CODES["frame"], engine=engine)
    assert out["dtype"].to_list() == ["Null", "Null"]
    assert out.schema["code"] == pl.Null


def _rebuilt(reads, fn):
    # Python values give the column no type on zero rows, whatever type it came with.
    @frame_step(reads=reads)
    def rebuilt(df):
        return df.with_columns(code=pl.Series([fn(x) for x in df["code"]]))
    return rebuilt


@pytest.mark.parametrize("before", [(), (anything,)], ids=["input", "after unknown columns"])
@pytest.mark.parametrize("kind, fn, codes, want", [
    (int, lambda x: x + 1, [1, 2], [2, 3]),
    (str, lambda x: x or "missing", ["a", None], ["a", "missing"]),
    (list[float], lambda x: [y * 2 for y in x], [[1.0], [2.5]], [[2.0], [5.0]]),
    (Account, lambda x: x, [{"opened": date(2020, 1, 1)}, None], [{"opened": date(2020, 1, 1)}, None]),
    (Currency, lambda x: x * 2, [Decimal("1.50"), Decimal("2")], [Decimal("3"), Decimal("4")]),
], ids=["int", "str", "list", "TypedDict", "Currency"])
def test_a_column_rebuilt_from_python_values_takes_the_type_reads_declares(engine, before, kind, fn, codes, want):
    out = flow(*before, _rebuilt({"code": kind}, fn), name="p").run(pl.DataFrame({"code": codes}), engine=engine)
    assert out["code"].to_list() == want


@pytest.mark.parametrize("before", [(), (anything,)], ids=["input", "after unknown columns"])
@pytest.mark.parametrize("after", [(), (_is_str,)], ids=["last", "read later"])
def test_nulls_rebuilt_as_values_take_the_type_reads_declares(engine, codes, before, after):
    out = flow(*before, _rebuilt({"code": str}, lambda x: x or "missing"), *after, name="p").run(codes, engine=engine)
    assert _first(out, "code") == "missing"


def test_nulls_rebuilt_as_values_of_no_declared_type_name_the_remedy_on_polars():
    pipeline = flow(_rebuilt(["code"], lambda x: x or "missing"), name="p")
    with pytest.raises(EngineError, match=r"'code' held only nulls and came back as String.*writes=\{'code': "):
        pipeline.run(CODES["frame"], engine="polars")


@pytest.mark.parametrize("kind", [Account, list[Account], Struct[Account]], ids=["TypedDict", "list", "Struct"])
def test_an_input_of_nulls_keeps_the_same_type_on_every_engine(kind):
    @frame_step(reads={"code": kind}, writes={"z": pl.Int64})
    def declared(df):
        return df.with_columns(z=pl.lit(1))

    @frame_step(reads={"code": kind})
    def unknown(df):
        return df.with_columns(z=pl.lit(1))

    for fn in (declared, unknown):
        for before in ((), (anything,)):
            outs = [flow(*before, fn, name="p").run(CODES["frame"], engine=e) for e in ENGINES]
            assert [out["code"].to_list() for out in outs] == [[None, None]] * 4
            assert len({out.schema["code"] for out in outs}) == 1


def test_a_record_with_a_date_field_may_be_null_on_every_row(engine):
    def unopened(account: Struct[Account] | None) -> bool:
        return account is None

    data = {"account": None}
    assert flow(unopened, name="p").run(data, engine=engine)["unopened"] is True
    assert flow(unopened, name="p").run(pl.DataFrame(data), engine=engine)["unopened"].to_list() == [True]


def _error(pipeline, data, engine):
    with pytest.raises((pl.exceptions.PolarsError, EngineError)) as raised:
        pipeline.run(data, engine=engine)
    return "\n".join([str(raised.value), *getattr(raised.value, "__notes__", ())])


def test_a_text_function_on_undeclared_nulls_names_the_remedy(engine, codes):
    message = _error(flow(_upper(["code"]), name="p"), codes, engine)
    assert "p/upper" in message
    assert "'code'" in message and "only nulls" in message and "reads={'code': str}" in message


def test_a_frame_step_of_unknown_columns_names_every_untyped_one(engine):
    @frame_step
    def upper(df):
        return df.with_columns(upper=pl.col("code").str.to_uppercase())

    message = _error(flow(upper, name="p"), {"code": None, "tags": [], "n": None}, engine)
    assert "'code', 'tags', 'n'" in message and "declare what the step reads, as in reads={'code': str}" in message


def test_an_error_no_untyped_column_can_explain_says_nothing_of_types(engine):
    @frame_step(reads=["n"], writes={"o": pl.Int64})
    def fails(df):
        return df.with_columns(o=pl.col("n").str.to_uppercase())

    @frame_step(reads=["code"], writes={"o": pl.Int64})
    def refuses(df):
        raise KeyError("no such model")

    assert "only nulls" not in _error(flow(fails, name="p"), {"n": 1, "code": None}, engine)
    with pytest.raises(KeyError) as raised:
        flow(refuses, name="p").run({"n": 1, "code": None}, engine=engine)
    assert "only nulls" not in "".join(raised.value.__notes__)
