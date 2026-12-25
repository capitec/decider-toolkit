"""`Struct[Item]`: a struct column as one record per row, read in a kernel."""
from __future__ import annotations

import datetime as dt
import gc
from decimal import Decimal as D
from typing import Literal, TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.pipeline._engine.run import Engine, FusedEngine
from decikit.pipeline.steps import allow_fallback, branch, flow, frame_step, step
from decikit.pipeline._engine.params import missing_as
from decikit.types import Currency, Struct, Text
from decikit.exceptions import FallbackWarning, MissingInputError, WiringError
from decikit.lab.testing import assert_equivalent

MODES = ("interpreted", "stepped", "fused")
COMPILED = ("stepped", "fused")
ST = pl.Struct({"income": pl.Float64, "age": pl.Int64})


class Applicant(TypedDict):
    income: float
    age: int


SCHEMA = (("income", float), ("age", int))


class WithStr(TypedDict):
    income: float
    name: str


class Mixed(TypedDict):
    income: float
    age: int
    flagged: bool


class JustIncome(TypedDict):
    income: float


class WithList(TypedDict):
    income: float
    amounts: list[float]


def afford(applicant: Struct[Applicant]) -> float:
    return applicant["income"] * 2.0 + applicant["age"]


def afford_dict(applicant: dict) -> float:
    return applicant["income"] * 2.0 + applicant["age"]


def frame(rows: list[dict | None]) -> pl.DataFrame:
    return pl.DataFrame({"applicant": rows}, schema={"applicant": ST})


FRAME = frame([{"income": 100.0, "age": 30}, {"income": 200.0, "age": 40}])


def test_two_fields_of_a_struct_agree_across_every_mode():
    out = assert_equivalent(flow(afford, name="p"), FRAME)
    assert out["afford"].to_list() == [230.0, 440.0]


@pytest.mark.parametrize("mode", COMPILED)
def test_a_struct_input_joins_the_shared_array_kernel(mode):
    exe = Engine.resolve(mode)().bind(flow(afford, name="p"))
    exe.run(FRAME)
    assert exe.fallbacks() == {}


def test_a_plain_dict_input_keeps_running_in_python():
    exe = FusedEngine().bind(flow(afford_dict, name="p"))
    with pytest.warns(FallbackWarning, match="no kernel takes"):
        out = exe.run(FRAME)
    assert out["afford_dict"].to_list() == [230.0, 440.0]
    assert "no kernel takes" in exe.fallbacks()["p/afford_dict"]


def test_float_int_and_bool_fields_all_read():
    def score_it(applicant: Struct[Mixed]) -> float:
        return applicant["income"] + applicant["age"] + (1.0 if applicant["flagged"] else 0.0)

    df = pl.DataFrame({"applicant": [{"income": 1.0, "age": 2, "flagged": True},
                                     {"income": 3.0, "age": 4, "flagged": False}]},
                      schema={"applicant": pl.Struct({"income": pl.Float64, "age": pl.Int64,
                                                      "flagged": pl.Boolean})})
    assert assert_equivalent(flow(score_it, name="p"), df)["score_it"].to_list() == [4.0, 7.0]


def mixed_score(applicant: Struct[Mixed]) -> float:
    return applicant["income"] + applicant["age"] + (1.0 if applicant["flagged"] else 0.0)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("field, text", [("income", "1200"), ("age", "2"), ("flagged", "False")])
def test_text_in_a_number_field_of_a_record_is_refused(mode, field, text):
    exe = Engine.resolve(mode)().bind(flow(mixed_score, name="p"))
    with pytest.raises(TypeError, match=f"'applicant.{field}'"):
        exe.run({"applicant": {"income": 1.0, "age": 2, "flagged": True, field: text}})


class Account(TypedDict):
    tier: Literal["gold", "silver"]
    code: Text
    name: str
    opened: dt.date
    limit: Currency
    closed: int | None
    rate: float
    years: int


def account_score(acct: Struct[Account]) -> float:
    return acct["rate"] * acct["years"] + (1.0 if acct["tier"] == "gold" else 0.0)


ACCOUNT = {"tier": "gold", "code": "AB", "name": "x", "opened": dt.date(2020, 1, 2), "limit": D("10.50"),
           "closed": None, "rate": 1.5, "years": 2}


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", (*MODES, "polars"))
@pytest.mark.parametrize("shape", ("record", "frame"))
def test_fields_that_are_not_numbers_read_beside_number_fields(engine, shape):
    rec = {"acct": ACCOUNT}
    out = flow(account_score, name="p").compile(engine).run(rec if shape == "record" else pl.DataFrame([rec]))
    assert (out if shape == "record" else out.row(0, named=True))["account_score"] == 4.0


def test_text_in_a_number_field_beside_text_fields_is_refused_on_interpreted():
    exe = Engine.resolve("interpreted")().bind(flow(account_score, name="p"))
    with pytest.raises(TypeError, match="'acct.rate'"):
        exe.run({"acct": {**ACCOUNT, "rate": "1.5"}})


@allow_fallback
def shown(applicant: Struct[Mixed]) -> str:
    return "{income} {age} {flagged}".format(**applicant)


@allow_fallback
def shown_if_any(applicant: Struct[Mixed] | None) -> str:
    return "none" if applicant is None else "{income} {age} {flagged}".format(**applicant)


@allow_fallback
def shown_or_filled(applicant: Struct[Mixed] = missing_as({"income": 0, "age": 1, "flagged": 0})) -> str:
    return "{income} {age} {flagged}".format(**applicant)


@pytest.mark.parametrize("engine", (*MODES, "polars"))
@pytest.mark.parametrize("fn, missing", [(shown, None), (shown_if_any, "none"), (shown_or_filled, "0.0 1 False")],
                         ids=["required", "optional", "filled"])
def test_a_step_in_python_reads_a_field_as_its_declared_type(engine, fn, missing):
    exe = flow(step(output="shown")(fn), name="p").compile(engine)

    def both(row):
        column = pl.Series("applicant", [row, row], strict=False)
        return exe.run({"applicant": row})["shown"], exe.run(column.to_frame())["shown"][1]

    assert both({"income": 3, "age": 2.0, "flagged": 2}) == ("3.0 2 True",) * 2
    assert both({"income": 3, "age": None, "flagged": True}) == ("3.0 None True",) * 2   # a missing number stays missing
    if missing is not None:
        assert exe.run({"applicant": None})["shown"] == missing
    for field, value, error in (("age", 2.5, ValueError), ("age", "2", TypeError), ("age", 2**63, OverflowError)):
        with pytest.raises(error, match=f"^input 'applicant.{field}'"):
            both({"income": 1.0, "age": 2, "flagged": True, field: value})


@pytest.mark.parametrize("mode", COMPILED)
def test_a_struct_column_of_no_rows_that_a_step_made_is_read(mode):
    @frame_step(reads={"n": int}, writes={"applicant": Struct[Applicant]})
    def made(df):
        return df.with_columns(applicant=pl.Series([{"income": 1, "age": 2}] * df.height, dtype=ST))

    exe = flow(made, afford, name="p").compile(mode)
    assert exe.run(pl.DataFrame({"n": pl.Series([], dtype=pl.Int64)}))["afford"].to_list() == []
    assert exe.run({"n": 1})["afford"] == 4.0


def test_two_steps_must_declare_the_same_fields_of_one_column():
    @step(output="doubled")
    def half(applicant: Struct[JustIncome]) -> float:
        return applicant["income"] / 2.0

    with pytest.raises(WiringError, match="an input column has one type"):
        FusedEngine().bind(flow(half, afford, name="p"))


def test_two_steps_sharing_one_item_read_the_same_column():
    @step(output="doubled")
    def half(applicant: Struct[Applicant]) -> float:
        return applicant["income"] / 2.0

    out = assert_equivalent(flow(half, afford, name="p"), FRAME)
    assert out["doubled"].to_list() == [50.0, 100.0]
    assert out["afford"].to_list() == [230.0, 440.0]


def test_a_field_the_step_does_not_declare_is_ignored():
    wide = pl.DataFrame({"applicant": [{"income": 100.0, "age": 30, "extra": 9.0}]},
                        schema={"applicant": pl.Struct({"income": pl.Float64, "age": pl.Int64,
                                                        "extra": pl.Float64})})
    assert assert_equivalent(flow(afford, name="p"), wide)["afford"].to_list() == [230.0]


@pytest.mark.parametrize("mode", COMPILED)
def test_a_null_struct_names_the_column(mode):
    exe = Engine.resolve(mode)().bind(flow(afford, name="p"))
    with pytest.raises(MissingInputError, match="input 'applicant' of step 'p/afford'"):
        exe.run(frame([{"income": 100.0, "age": 30}, None]))
    with pytest.raises(MissingInputError, match="input 'applicant'"):
        exe.run({"applicant": None})


@pytest.mark.parametrize("mode", COMPILED)
def test_a_null_field_names_the_field(mode):
    exe = Engine.resolve(mode)().bind(flow(afford, name="p"))
    with pytest.raises(MissingInputError, match=r"input 'applicant\.age'"):
        exe.run(frame([{"income": 100.0, "age": None}]))
    with pytest.raises(MissingInputError, match=r"input 'applicant\.age'"):
        exe.run({"applicant": {"income": 100.0, "age": None}})


@pytest.mark.parametrize("mode", MODES)
def test_an_absent_struct_column_says_it_is_absent(mode):
    exe = Engine.resolve(mode)().bind(flow(afford, name="p"))
    with pytest.raises(MissingInputError, match="is not in the input frame or record"):
        exe.run({})
    with pytest.raises(MissingInputError, match="is not in the input frame or record"):
        exe.run(pl.DataFrame({"other": [1.0]}))


def test_a_record_without_a_declared_field_names_the_field():
    exe = FusedEngine().bind(flow(afford, name="p"))
    with pytest.raises(ValueError, match="has no field 'age' on row 0"):
        exe.run({"applicant": {"income": 100.0}})


def test_a_column_without_a_declared_field_names_the_field():
    exe = FusedEngine().bind(flow(afford, name="p"))
    narrow = pl.DataFrame({"applicant": [{"income": 100.0}]},
                          schema={"applicant": pl.Struct({"income": pl.Float64})})
    with pytest.raises(ValueError, match=r"declares field\(s\) \['age'\]"):
        exe.run(narrow)


def test_a_column_that_is_not_a_struct_says_so():
    exe = FusedEngine().bind(flow(afford, name="p"))
    with pytest.raises(TypeError, match="holds float64 values, not structs"):
        exe.run(pl.DataFrame({"applicant": [1.0]}))


def test_a_field_type_no_record_holds_keeps_the_step_in_python():
    def afford_str(applicant: Struct[WithStr]) -> float:
        return applicant["income"] * 2.0

    df = pl.DataFrame({"applicant": [{"income": 100.0, "name": "a"}]},
                      schema={"applicant": pl.Struct({"income": pl.Float64, "name": pl.String})})
    exe = FusedEngine().bind(flow(afford_str, name="p"))
    with pytest.warns(UserWarning, match=r"reads field 'applicant\.name' as <class 'str'>"):
        assert exe.run(df)["afford_str"].to_list() == [200.0]


def test_a_nested_field_is_refused_at_bind_and_points_at_dict():
    def afford_list(applicant: Struct[WithList]) -> float:
        return applicant["income"] + sum(applicant["amounts"])

    with pytest.raises(TypeError, match=r"field 'amounts' is list\[float\].*as dict"):
        FusedEngine().bind(flow(afford_list, name="p"))


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")   # a `str` output keeps the step in Python, one compiled call per row
def test_a_struct_reaches_a_step_that_runs_one_compiled_call_per_row():
    def label(applicant: Struct[Applicant]) -> str:
        return "hi" if applicant["income"] > 150.0 else "lo"

    out = assert_equivalent(flow(label, name="p"), FRAME)
    assert out["label"].to_list() == ["lo", "hi"]


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("mode", MODES)
def test_dividing_by_zero_still_raises_on_the_per_row_path(mode):
    # A record's fields are numpy scalars, so only a compiled dispatcher is ever handed one:
    # numba's python error model raises here exactly as a Python body does.
    def label(applicant: Struct[Applicant]) -> str:
        return "hi" if applicant["income"] / applicant["age"] > 1.0 else "lo"

    exe = Engine.resolve(mode)().bind(flow(label, name="p"))
    with pytest.raises(ZeroDivisionError):
        exe.run(frame([{"income": 1.0, "age": 0}]))


def test_a_fill_keeps_the_step_in_python():
    def afford_fill(applicant: Struct[Applicant] = missing_as({"income": 0.0, "age": 0})) -> float:
        return applicant["income"] * 2.0 + applicant["age"]

    exe = FusedEngine().bind(flow(afford_fill, name="p"))
    with pytest.warns(UserWarning, match="which a kernel record can't hold"):
        assert exe.run(frame([{"income": 100.0, "age": 30}, None]))["afford_fill"].to_list() == [230.0, 0.0]


def test_a_branch_reads_the_rows_of_its_own_arm():
    def rich(applicant: Struct[Applicant]) -> bool:
        return applicant["income"] > 150.0

    @step(output="amount")
    def double(applicant: Struct[Applicant]) -> float:
        return applicant["income"] * 2.0

    @step(output="amount")
    def triple(applicant: Struct[Applicant]) -> float:
        return applicant["income"] * 3.0

    pipeline = flow(branch(rich, double, triple, modifies=["amount"], name="by"), name="p")
    out = assert_equivalent(pipeline, FRAME)
    assert out["amount"].to_list() == [300.0, 400.0]


def test_a_null_struct_on_a_row_another_arm_handles_is_not_an_error():
    def wanted(flag: bool) -> bool:
        return flag

    @step(output="amount")
    def uses(applicant: Struct[Applicant]) -> float:
        return applicant["income"] * 2.0 + applicant["age"]

    @step(output="amount")
    def zero(flag: bool) -> float:
        return 0.0

    df = pl.DataFrame({"applicant": [{"income": 100.0, "age": 30}, None], "flag": [True, False]},
                      schema={"applicant": ST, "flag": pl.Boolean})
    pipeline = flow(branch(wanted, uses, zero, modifies=["amount"], name="by"), name="p")
    assert assert_equivalent(pipeline, df)["amount"].to_list() == [230.0, 0.0]


def _big(n: int) -> pl.DataFrame:
    # Above FrameView's borrow threshold, so the boundary hands back views of Arrow memory.
    income = np.arange(n, dtype=np.float64)
    return pl.DataFrame({"income": income, "age": np.arange(n, dtype=np.int64) % 70}).select(
        pl.struct(["income", "age"]).alias("applicant"))


def test_records_stay_valid_after_the_arrow_export_is_released():
    n = 5000
    df = _big(n)
    expected = (df["applicant"].struct.field("income").to_numpy() * 2.0
                + df["applicant"].struct.field("age").to_numpy())
    exe = FusedEngine().bind(flow(afford, name="p"))
    state, params = exe.prepare(df)
    del df
    for _ in exe.runner.iterate(exe.plan, state, params):
        # Frees every Arrow export the boundary no longer holds; a record that
        # borrowed one instead of copying reads freed memory from here on.
        gc.collect()
    assert state.column("afford").to_numpy().tolist() == expected.tolist()
    records = state.representation(state.versions("applicant")[0], ("struct", SCHEMA), None)
    assert records.base is None, "the records must own their memory, not borrow Arrow's"


def test_a_struct_reaches_the_kernel_through_the_frame_path_too():
    @frame_step(reads=["applicant"], writes={"seen": float})
    def mark(df):
        return df.with_columns(seen=pl.lit(1.0))

    exe = FusedEngine().bind(flow(mark, afford, name="p"))
    assert exe.run({"applicant": {"income": 100.0, "age": 30}})["afford"] == 230.0


def test_an_overridden_struct_column_is_read_from_the_new_values():
    exe = FusedEngine().bind(flow(afford, name="p"))
    session = exe.session(FRAME)
    session.set("applicant", [{"income": 1.0, "age": 2}, {"income": 3.0, "age": 4}])
    session.resume()
    assert session.state.column("afford").to_list() == [4.0, 10.0]
