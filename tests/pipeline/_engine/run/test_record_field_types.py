"""The fields of a TypedDict are read as a step's own inputs and outputs are: an alias as its type, an amount with its scale."""
import datetime as dt
import decimal
import types
from typing import Annotated, Any, Callable, Literal, NotRequired, ReadOnly, TypedDict

import polars as pl
import pydantic
import pytest

from decikit._tooling.serving import RequestHandler
from decikit.exceptions import IRError
from decikit.pipeline import param
from decikit.pipeline._engine.compile.declared import may_hold
from decikit.pipeline._engine.types import unalias
from decikit.pipeline.config import JsonFileStore
from decikit.pipeline.steps import allow_fallback, each, flow, step
from decikit.types import Currency, Decimal
from decikit.types.measures import Percent

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")  # dict outputs run in Python

ENGINES = ("interpreted", "stepped", "fused", "polars")
D = decimal.Decimal
type Rate = float | None
type Deeper = Rate | str
type Rand = Currency["R"]
type Opt[T] = T | None
type Same[T] = T
type Listed[T] = list[T]
type Swapped[K, V] = dict[V, K]
type Several[*Ts] = tuple[*Ts]
type Json = dict[str, Json] | list[Json] | str | int | float | bool | None
type Tree[T] = dict[str, Tree[T]] | T


class Quote(TypedDict):
    fee: Decimal[18, 2]
    months: int


class Money(TypedDict):
    fee: Currency
    months: int


class Shapes(TypedDict):
    direct: Decimal[18, 2]
    maybe: Decimal[18, 2] | None
    alias: Rand
    listed: list[Decimal[9, 1]]
    inner: Quote
    readonly: ReadOnly[Decimal[18, 3]]
    noted: Annotated[NotRequired[Decimal[18, 2]], "a note"]
    generic: Opt[Decimal[18, 2]]
    generics: Listed[Decimal[18, 2]]
    share: Annotated[float, Percent()]


def returning(declared: Any, value: Any, name: str = "p"):
    def out(x: float):
        return value

    out.__annotations__ = {"x": float, "return": declared}
    return flow(step(out), name=name)


def row(declared: Any, value: Any, engine: str) -> tuple[Any, pl.DataType]:
    column = returning(declared, value).run(pl.DataFrame({"x": [1.0]}), engine=engine)["out"]
    return column.to_list()[0], column.dtype


QUOTE = pl.Struct({"fee": pl.Decimal(38, 2), "months": pl.Int64})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("declared, value, want, dtype", [
    (Quote, {"fee": Decimal("1.25", 2), "months": 12}, {"fee": D("1.25"), "months": 12}, QUOTE),
    (list[Quote], [{"fee": Decimal("1.25", 2), "months": 12}], [{"fee": D("1.25"), "months": 12}], pl.List(QUOTE)),
    (Shapes, {"direct": Decimal("1.25", 2), "maybe": None, "alias": Currency(2), "listed": [Decimal("1.5", 1)],
              "inner": {"fee": Decimal(3, 2), "months": 1}, "readonly": Decimal("1.125", 3),
              "generic": Decimal("1.25", 2), "generics": [Decimal("1.25", 2)], "share": 0.5},
     {"direct": D("1.25"), "maybe": None, "alias": D(2), "listed": [D("1.5")], "inner": {"fee": D(3), "months": 1},
      "readonly": D("1.125"), "noted": None, "generic": D("1.25"), "generics": [D("1.25")], "share": 0.5},
     pl.Struct({"direct": pl.Decimal(38, 2), "maybe": pl.Decimal(38, 2), "alias": pl.Decimal(38, 4),
                "listed": pl.List(pl.Decimal(38, 1)), "inner": QUOTE, "readonly": pl.Decimal(38, 3),
                "noted": pl.Decimal(38, 2), "generic": pl.Decimal(38, 2), "generics": pl.List(pl.Decimal(38, 2)), "share": pl.Float64})),
], ids=["a record", "a list of them", "every way to write a field"])
def test_an_amount_in_a_returned_record_is_a_decimal_column_of_its_own_scale(engine, declared, value, want, dtype):
    assert row(declared, value, engine) == (want, dtype)
    assert returning(declared, value).run({"x": 1.0}, engine=engine)["out"] == value


def test_a_service_answers_with_an_amount_in_a_returned_record(tmp_path):
    store = JsonFileStore(basepath=str(tmp_path))
    store.create_version({"params": {}})
    handler = RequestHandler(store, returning(Quote, {"fee": Decimal("1.25", 2), "months": 12}))
    handler.stage()
    handler.activate()
    assert handler.process_fn(b'{"x": 1.0}', "application/json", "application/json").content == (
        b'{"x":1.0,"out":{"fee":"1.25","months":12}}')


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("data", [{"x": 1.0}, pl.DataFrame({"x": [1.0]})], ids=["record", "frame"])
@pytest.mark.parametrize("declared, value, field, said", [
    (Money, {"fee": Currency(3), "months": 2.7}, "months", "valid integer"),
    (Money, {"fees": Currency(3), "months": 2}, "fee", "Field required"),
    (Money, {"fee": Decimal("1.12345", 5), "months": 2}, "fee", "at most 4 decimals"),
    (Money, {"fee": 0.1 + 0.2, "months": 2}, "fee", "at most 4 decimals"),
    (Money, {"fee": "1.5", "months": 2}, "fee", "at most 4 decimals"),
    (Money, {"fee": True, "months": 2}, "fee", "at most 4 decimals"),
    (Money, {"fee": D("NaN"), "months": 2}, "fee", "at most 4 decimals"),
    (Money, {"fee": 922337203685477.5, "months": 2}, "fee", "at most 4 decimals"),
    (Quote, {"fee": Currency("1.255"), "months": 2}, "fee", r"at most 2 decimals; return Decimal\(x, 2\)"),
    (list[Money], [{"fee": Currency(3), "months": 2.7}], "0.months", "valid integer"),
    (Opt[Money], {"fee": Currency(3), "months": 2.7}, "months", "valid integer"),
])
def test_a_returned_record_that_holds_an_amount_is_checked_like_any_other(engine, data, declared, value, field, said):
    with pytest.raises(ValueError, match=rf"step p/out: output 'out' row 0, field {field}: .*{said}"):
        returning(declared, value).run(data, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fee", [Currency("1.5"), Decimal("1.5", 1), Decimal("1.50000", 5), D("1.5"), 1.5, 2, 1.1, 370002970.4311], ids=repr)
def test_an_amount_or_a_number_it_holds_exactly_is_returned_as_it_is(engine, fee):
    value = {"fee": fee, "months": 2}
    assert returning(Money, value).run({"x": 1.0}, engine=engine)["out"] == value
    assert row(Money, value, engine)[0] == {"fee": D(str(Decimal(fee, 4))), "months": 2}


@pytest.mark.parametrize("n", [1, 1_100])
def test_a_wrong_field_beside_an_amount_is_refused_for_every_number_of_items(n):
    pipeline = flow(each("items", returning(Money, {"fee": Currency(3), "months": 2.7}, "item"), name="items"), name="p")
    with pytest.raises(ValueError, match="output 'out' row 0, field months: Input should be a valid integer"):
        pipeline.run({"items": [{"x": 1.0}] * n})


class Loan(TypedDict):
    amount: float
    direct: NotRequired[float | None]
    alias: NotRequired[Rate]
    deeper: NotRequired[Deeper]
    anything: NotRequired[Any]
    choice: NotRequired[Literal["a", None]]
    generic: NotRequired[Opt[float]]
    noted: NotRequired[Annotated[Opt[float], "a note"]]
    joined: NotRequired[Opt[float] | str]
    same: NotRequired[Same[float | None]]
    term: NotRequired[int]


SENT = {"amount": 1.0, "direct": None, "alias": None, "deeper": None, "anything": None, "choice": None,
        "generic": None, "noted": None, "joined": None, "same": None}


def keys(loan: Loan) -> str:
    return " ".join(loan)


def keys_of_each(loans: list[Loan]) -> str:
    return " ".join(k for loan in loans for k in loan)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fn, value", [(keys, SENT), (keys_of_each, [SENT])], ids=["a record", "a list of them"])
def test_a_none_sent_for_a_key_whose_type_has_none_reaches_the_step(engine, fn, value):
    data = {next(iter(fn.__annotations__)): value}
    assert flow(fn, name="p").run(data, engine=engine)[fn.__name__] == " ".join(SENT)
    assert flow(fn, name="p").run(pl.DataFrame([data]), engine=engine)[fn.__name__].to_list() == [" ".join(SENT)]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_none_for_a_key_whose_type_has_no_none_is_a_key_left_out(engine):
    assert flow(keys, name="p").run({"loan": {"amount": 1.0, "term": None}}, engine=engine)["keys"] == "amount"


def _elsewhere():
    # A module that imports `datetime` for a type checker only.
    module = types.ModuleType("loans")
    exec("from typing import TypedDict\nclass Dated(TypedDict):\n    opened: 'dt.date'\n", module.__dict__)
    return module.Dated


@pytest.mark.parametrize("engine", ENGINES)
def test_a_type_imported_only_for_a_type_checker_is_named_with_its_record(engine):
    def opened(loan) -> int:
        return 1

    opened.__annotations__ = {"loan": _elsewhere(), "return": int}
    with pytest.raises(IRError, match=r"^Dated: the type of a field names 'dt', which .* does not have at run time\. Import it"):
        flow(opened, name="p").run({"loan": {"opened": dt.date(2026, 1, 1)}}, engine=engine)


@pytest.mark.parametrize("alias, named", [
    (Opt[float], float | None), (Same[Opt[int]], int | None), (Swapped[int, str], dict[str, int]),
    (Several[int, str], tuple[int, str]),
], ids=str)
def test_a_generic_alias_is_the_type_it_names_with_its_arguments_in_place(alias, named):
    assert unalias(alias) == named


class Message(TypedDict):
    body: Json
    n: int


class Nested(TypedDict):
    body: Tree[int]
    n: int


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("declared", [Message, Nested])
def test_a_field_whose_alias_names_itself_is_read_and_returned(engine, declared):
    def n(message) -> int:
        return message["n"]

    n.__annotations__["message"] = declared
    value = {"body": {"a": 1}, "n": 1}
    assert flow(allow_fallback(n), name="p").run({"message": value}, engine=engine)["n"] == 1
    assert flow(allow_fallback(n), name="p").run(pl.DataFrame({"message": [value]}), engine=engine)["n"].to_list() == [1]
    assert returning(declared, value).run({"x": 1.0}, engine=engine)["out"] == value
    if engine != "polars":   # which needs a column's dtype, and this type names none
        assert row(declared, value, engine)[0] == value


@pytest.mark.parametrize("declared, held", [
    (Json, False), (list[Json], False), (Tree[int], False), (Tree[dt.datetime], True),
    (Callable[[int], str], False), (tuple[Callable[[int], str], dt.datetime], True),
], ids=str)
def test_a_type_that_names_itself_or_cannot_be_hashed_is_searched_to_its_end(declared, held):
    assert may_hold(declared, kind=dt.datetime) is held


@pytest.mark.parametrize("declared, default", [
    (list[Currency], [Currency(1)]), (dict[str, Currency], {"a": Currency(1)}), (Quote, {"fee": Decimal(1, 2), "months": 1}),
], ids=["list", "dict", "record"])
def test_a_param_that_holds_an_amount_inside_is_refused_when_the_pipeline_is_built(declared, default):
    def cap(x: float, caps=param(default)) -> str:
        return repr(caps)

    cap.__annotations__["caps"] = declared
    with pytest.raises(pydantic.errors.PydanticSchemaGenerationError, match="Unable to generate pydantic-core schema"):
        flow(allow_fallback(cap), name="p").run({"x": 1.0})


@pytest.mark.parametrize("declared", [Currency, Currency | None, Decimal[18, 2], Currency["R"]], ids=str)
def test_a_pydantic_model_takes_only_an_amount_for_an_amount(declared):
    model = pydantic.create_model("Fee", __config__={"arbitrary_types_allowed": True}, fee=declared)
    assert model(fee=Currency(1) if declared != Decimal[18, 2] else Decimal(1, 2)).fee == 1
    with pytest.raises(pydantic.ValidationError, match="Input should be an instance of"):
        model(fee="junk")


class Paid(TypedDict):
    on: dt.date
    fee: Currency
    other: Decimal[18, 2] | None


def test_a_service_reads_the_dates_of_a_record_and_leaves_its_amounts_as_sent(tmp_path):
    def seen(paid: Paid) -> str:
        return repr(paid)

    store = JsonFileStore(basepath=str(tmp_path))
    store.create_version({"params": {}})
    handler = RequestHandler(store, flow(seen, name="p"))
    handler.stage()
    handler.activate()
    sent = b'{"paid": {"on": "2026-01-31", "fee": 1.5, "other": "2.555"}}'
    assert b"{'on': datetime.date(2026, 1, 31), 'fee': 1.5, 'other': '2.555'}" in handler.process_fn(
        sent, "application/json", "application/json").content
