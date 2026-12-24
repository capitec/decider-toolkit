"""A `NotRequired` key an item leaves out is absent for every step that reads it, in a frame as in a record."""
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NotRequired, Required, TypedDict

import polars as pl
import pytest
from typing_extensions import ReadOnly

from decikit.pipeline import branch, each, flow, frame_step, missing_as, step
from decikit.types import Struct

if TYPE_CHECKING:
    import datetime as dt

    from annotated_types import Ge
    from somewhere import Box

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
ENGINES = pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])


class Loan(TypedDict):
    amount: int
    term: NotRequired[int]
    note: NotRequired[str | None]


class Amounts(TypedDict):
    amount: float
    term: NotRequired[float]


class Quoted(TypedDict, total=False):
    amount: "Required[int]"
    term: int


class Postponed(TypedDict):
    amount: int
    term: "NotRequired[int]"


class Frozen(TypedDict):
    amount: int
    term: "ReadOnly[NotRequired[int]]"


class Unresolved(TypedDict):
    amount: int
    opened: "dt.date"
    wrong: "int[str]"
    term: "NotRequired[int]"
    closed: "NotRequired[dt.date]"
    limit: "NotRequired[Annotated[int, Ge(0)]]"
    box: "NotRequired[Box[int]]"
    due: "NotRequired[When]"
    paid: "NotRequired[dt.date | None]"


type When = dt.date
type MaybeInt = int | None
type Loans = list[Loan]


class Loose(TypedDict):
    amount: int
    any: NotRequired[Any]
    alias: NotRequired[MaybeInt]


class Item(TypedDict):
    loan: Loan
    fee: NotRequired[int]


LOANS = [{"amount": 1}, {"amount": 2, "term": 3}, {"amount": 3, "note": None}, {"amount": 4, "note": "n"}]
TERMS = [12, 3, 12, 12]


def term(loan: Loan) -> int:
    return loan.get("term", 12)


def terms(loans: list[Loan]) -> list[int]:
    return [x.get("term", 12) for x in loans]


def frame_and_record(pipeline, engine, record: dict[str, Any], out: str, rows: int = 2):
    exe = pipeline.compile(engine)
    frame = exe.run(pl.DataFrame([record] * rows, infer_schema_length=None))[out].to_list()
    assert frame == [frame[0]] * rows
    return frame[0], exe.run(record)[out]


LOAN = pl.Struct({"amount": pl.Int64, "term": pl.Int64, "note": pl.String})


@frame_step(reads=["raw"], writes={"loans": pl.List(LOAN)})
def load(df):
    return df.with_columns(loans=pl.col("raw"))


@ENGINES
@pytest.mark.parametrize("copies", [1, 300], ids=["item by item", "exploded by polars"])
def test_an_item_field_leaves_the_key_out(engine, copies):
    pipeline = flow(each("items", flow(term, name="item"), name="items"), name="p")
    items = [{"loan": x} for x in LOANS] * copies
    for got in frame_and_record(pipeline, engine, {"items": items}, "items"):
        assert [x["term"] for x in got] == TERMS * copies


@ENGINES
def test_an_item_of_a_nested_each_leaves_the_key_out(engine):
    inner = each("loans", flow(term, name="one"), name="inner")
    pipeline = flow(each("customers", flow(inner, name="customer"), name="customers"), name="p")
    record = {"customers": [{"loans": [{"loan": x} for x in LOANS]}, {"loans": []}]}
    for got in frame_and_record(pipeline, engine, record, "customers"):
        assert [[x["term"] for x in c["loans"]] for c in got] == [TERMS, []]


@ENGINES
@pytest.mark.parametrize("copies", [1, 300], ids=["item by item", "exploded by polars"])
def test_a_step_after_an_each_reads_items_without_the_key(engine, copies):
    def total(items: list[Item]) -> int:
        return sum(x.get("fee", 7) + x["loan"].get("term", 12) for x in items)

    pipeline = flow(each("items", flow(term, name="item"), name="each_item"), total, name="p")
    items = [{"loan": LOANS[0]}, {"loan": LOANS[1], "fee": 1}] * copies
    assert frame_and_record(pipeline, engine, {"items": items}, "total") == ((7 + 12 + 1 + 3) * copies,) * 2


@ENGINES
def test_a_column_a_frame_step_wrote_leaves_the_key_out(engine):
    assert frame_and_record(flow(load, terms, name="p"), engine, {"raw": LOANS}, "terms") == (TERMS, TERMS)


@ENGINES
def test_a_column_frame_steps_wrote_in_the_arms_of_a_branch_leaves_the_key_out(engine):
    def rich(income: float) -> bool:
        return income > 5.0

    @frame_step(reads=["raw"], writes={"loans": pl.List(LOAN)})
    def turned(df):
        return df.with_columns(loans=pl.col("raw").list.reverse())

    pipeline = flow(branch(rich, load, turned, modifies=["loans"], name="pick"), terms, name="p")
    df = pl.DataFrame({"raw": [LOANS] * 3, "income": [9.0, 1.0, 9.0]})
    assert pipeline.compile(engine).run(df)["terms"].to_list() == [TERMS, TERMS[::-1], TERMS]


@ENGINES
def test_a_value_an_untyped_step_passes_on_leaves_the_key_out(engine):
    def loan(raw: list[dict]) -> dict:
        return raw[0]

    assert frame_and_record(flow(loan, term, name="p"), engine, {"raw": LOANS}, "term") == (12, 12)


@ENGINES
def test_a_tuple_a_step_makes_of_the_items_leaves_the_key_out(engine):
    def loans(raw: list[dict]) -> tuple:
        return tuple(raw)

    def optional(loans: tuple[Loan, ...]) -> list[bool]:
        return ["term" in x for x in loans]

    assert frame_and_record(flow(loans, optional, name="p"), engine, {"raw": LOANS[:2]}, "optional") == ([False, True],) * 2


@ENGINES
def test_a_nullable_key_and_a_missing_as_fill_keep_their_null(engine):
    def notes(loans: list[Loan] = missing_as([{"amount": 0, "term": None}])) -> list[str]:
        return [f"{x.get('term', '-')}/{x.get('note', '-')}" for x in loans]

    df = pl.DataFrame({"raw": [LOANS, None]})
    assert flow(load, notes, name="p").compile(engine).run(df)["notes"].to_list() == [
        ["-/None", "3/None", "-/None", "-/n"], ["None/-"]]


@ENGINES
@pytest.mark.parametrize("item", [Quoted, Postponed, Frozen])
def test_a_key_whose_annotation_is_a_string_is_still_optional(engine, item):
    # What `from __future__ import annotations` makes of every annotation in a module.
    def direct(raw: list[item]) -> list[bool]:
        return ["term" in x for x in raw]

    def required(raw: list[item]) -> list[bool]:
        return ["amount" in x for x in raw]

    rows = [{"amount": 1}, {"amount": None, "term": 3}]
    pipeline = flow(direct, required, name="p")
    assert frame_and_record(pipeline, engine, {"raw": rows}, "direct") == ([False, True],) * 2
    assert frame_and_record(pipeline, engine, {"raw": rows}, "required") == ([True, True],) * 2


@ENGINES
def test_a_key_inside_a_dict_or_an_optional_struct_is_left_out(engine):
    def by_name(named: dict[str, Loan]) -> list[bool]:
        return ["term" in x for x in named.values()]

    def in_struct(one: Struct[Amounts] | None) -> bool | None:
        return None if one is None else "term" in one

    rows = [{"named": {"a": x, "b": LOANS[1]}, "one": {"amount": 1.0} | y}
            for x, y in ((LOANS[0], {}), (LOANS[1], {"term": 2.0}))]
    exe = flow(by_name, in_struct, name="p").compile(engine)
    out = exe.run(pl.DataFrame(rows))
    assert out["by_name"].to_list() == [exe.run(r)["by_name"] for r in rows] == [[False, True], [True, True]]
    assert out["in_struct"].to_list() == [exe.run(r)["in_struct"] for r in rows] == [False, True]


@ENGINES
@pytest.mark.parametrize("loans", [Sequence[Loan], tuple[Loan, ...], tuple[Loan, Loan], Loans, Loans | None])
def test_an_item_of_any_list_type_leaves_the_key_out(engine, loans):
    def direct(raw: loans) -> list[bool]:
        return ["term" in x for x in raw]

    def loaded(loans: loans) -> list[bool]:
        return ["term" in x for x in loans]

    pipeline = flow(load, direct, loaded, name="p")
    for out in ("direct", "loaded"):
        assert frame_and_record(pipeline, engine, {"raw": LOANS[:2]}, out) == ([False, True],) * 2


@ENGINES
def test_a_value_of_a_mapping_leaves_the_key_out(engine):
    def named(raw: list[Mapping[str, Loan]]) -> list[bool]:
        return ["term" in x["a"] for x in raw]

    raw = [{"a": x} for x in LOANS[:2]]
    assert frame_and_record(flow(named, name="p"), engine, {"raw": raw}, "named") == ([False, True],) * 2


@ENGINES
def test_a_type_name_that_does_not_resolve_stops_no_run(engine):
    # What a type imported only under `TYPE_CHECKING` is when the pipeline runs.
    def keys(loan: Unresolved) -> str:
        return " ".join(loan)

    def direct(raw: list[Unresolved]) -> list[str]:
        return [" ".join(x) for x in raw]

    def loaded(loans: list[Unresolved]) -> list[str]:
        return [" ".join(x) for x in loans]

    @frame_step(reads=["raw"], writes=["loans"])
    def as_is(df):
        return df.with_columns(loans=pl.col("raw"))

    given = {"amount": 1, "opened": 2, "wrong": 3, "paid": None}
    raw = [given, given | {"term": 1, "closed": 2, "limit": 3, "box": 4, "due": 5}]
    want = ["amount opened wrong paid", "amount opened wrong paid term closed limit box due"]
    pipeline = flow(as_is, direct, loaded, name="p")
    assert frame_and_record(pipeline, engine, {"raw": raw}, "direct") == (want, want)
    assert frame_and_record(pipeline, engine, {"raw": raw}, "loaded") == (want, want)
    items = flow(each("items", flow(keys, name="item"), name="items"), name="p")
    for got in frame_and_record(items, engine, {"items": [{"loan": x} for x in raw]}, "items"):
        assert [x["keys"] for x in got] == want

    def loan(amount: int) -> dict:
        return {"amount": amount}

    assert frame_and_record(flow(loan, keys, name="p"), engine, {"amount": 1}, "keys") == ("amount", "amount")


@ENGINES
def test_a_null_a_step_returns_stays_when_the_type_of_the_key_allows_one(engine):
    def rich(amount: int) -> bool:
        return amount > 1

    def loan(amount: int) -> Loose:
        return {"amount": amount, "any": None, "alias": None}

    def untyped(amount: int) -> dict:
        return {"amount": amount, "any": None, "alias": None}

    def richer(amount: int) -> Loose:
        return {"amount": amount, "any": None, "alias": None}

    def keys(loan: Loose) -> str:
        return " ".join(loan)

    either = branch(rich, step(richer).relabel(writes={"richer": "loan"}), loan, modifies=["loan"], name="either")
    for first in (loan, step(untyped).relabel(writes={"untyped": "loan"}), either):
        pipeline = flow(first, keys, name="p")
        assert frame_and_record(pipeline, engine, {"amount": 1}, "keys") == ("amount any alias",) * 2


@ENGINES
def test_a_null_in_a_list_a_step_returned_stays_in_an_each_and_after_it(engine):
    class Made(TypedDict):
        loan: Loose

    def items(amount: int) -> list[Made]:
        return [{"loan": {"amount": amount, "any": None, "alias": None}}]

    def keys(loan: Loose) -> str:
        return " ".join(loan)

    def after(items: list[Made]) -> list[str]:
        return [items[0]["keys"], " ".join(items[0]["loan"])]

    pipeline = flow(items, each("items", flow(keys, name="item"), name="each_item"), after, name="p")
    assert frame_and_record(pipeline, engine, {"amount": 1}, "after") == (["amount any alias"] * 2,) * 2


@ENGINES
def test_a_key_that_may_hold_anything_is_left_out_of_what_polars_filled(engine):
    def rich(income: float) -> bool:
        return income > 5.0

    @frame_step(reads=["raw"], writes=["loans"])
    def as_is(df):
        return df.with_columns(loans=pl.col("raw"))

    @frame_step(reads=["raw"], writes=["loans"])
    def turned(df):
        return df.with_columns(loans=pl.col("raw").list.reverse())

    def keys(loan: Loose) -> str:
        return " ".join(loan)

    def loaded(loans: list[Loose]) -> list[str]:
        return [" ".join(x) for x in loans]

    raw = [{"amount": 1}, {"amount": 2, "any": 1, "alias": 2}]
    want = ["amount", "amount any alias"]
    items = flow(each("items", flow(keys, name="item"), name="items"), name="p")
    for got in frame_and_record(items, engine, {"items": [{"loan": x} for x in raw]}, "items"):
        assert [x["keys"] for x in got] == want
    assert frame_and_record(flow(as_is, loaded, name="p"), engine, {"raw": raw}, "loaded") == (want, want)
    if engine != "polars":   # it needs the dtype of `loans`, which neither arm declares
        pick = flow(branch(rich, as_is, turned, modifies=["loans"], name="pick"), loaded, name="p")
        assert frame_and_record(pick, engine, {"raw": raw, "income": 9.0}, "loaded") == (want, want)
