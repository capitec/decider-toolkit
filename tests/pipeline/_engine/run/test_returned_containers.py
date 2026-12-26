"""What a Python step puts inside a dict, a list or a tuple: kept as it is, save for what a caller or a column cannot read."""
from decimal import Decimal as D
from typing import Any, NamedTuple, TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.pipeline.steps import allow_fallback, each, flow
from decikit.types import Columnar, Text
from decikit.types.decimal import Currency

pytestmark = [pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"]),
              pytest.mark.filterwarnings("ignore::decikit.exceptions.HiddenStateWarning")]   # what `returning` answers with


class Pay(NamedTuple):
    month: int
    due: float


class Why(NamedTuple):
    code: str
    points: int


class Fee(NamedTuple):
    code: str
    amount: Currency


class Reason(TypedDict):
    code: str
    points: float


class Loose(TypedDict):
    part: Any


def returning(value: Any, declared: Any, reads: Any = float) -> Any:
    """A step `f` that returns `value`, or what it makes of the `x` it reads."""
    def f(x):
        return value(x) if callable(value) else value

    f.__annotations__ = {"x": reads, "return": declared}
    return allow_fallback(f)


BIG = D("24691357802469.1356")   # past what a float holds


@pytest.mark.parametrize("declared, value, column", [
    (list[Pay], [Pay(1, 1.5), Pay(2, 1.5)], [{"month": 1, "due": 1.5}, {"month": 2, "due": 1.5}]),
    (list, [Pay(1, 1.5)], [{"month": 1, "due": 1.5}]),
    (list[Why], [Why("A1", 5)], [{"code": "A1", "points": 5}]),
    (dict[str, Any], {"first": Why("A1", 5)}, {"first": {"code": "A1", "points": 5}}),
    (dict, {"fee": Fee("A1", Currency(BIG))}, {"fee": {"code": "A1", "amount": BIG}}),
    (dict, {"pair": ("A1", 5)}, {"pair": ["A1", "5"]}),
    (dict, {"pair": (Currency(1), Currency(BIG))}, {"pair": [D(1), BIG]}),
], ids=repr)
def test_a_tuple_keeps_its_kind_and_a_named_one_its_field_names(engine, declared, value, column):
    step = returning(value, declared)
    exe = flow(step, name="p").compile(engine)
    assert exe.run({"x": 1.0})["f"] is value
    assert exe.run(pl.DataFrame({"x": [1.0, 2.0]}))["f"].to_list() == [column] * 2

    exe = flow(each("items", flow(step, name="item"), name="items"), name="p").compile(engine)
    assert exe.run(pl.DataFrame({"items": [[{"x": 1.0}]]}))["items"].to_list() == [[{"x": 1.0, "f": column}]]


@pytest.mark.parametrize("declared, value", [
    (list[Reason], [{"code": "A1", "points": 1.5}] * 3), (dict, {"reasons": [{"code": "A1", "points": 1.5}] * 3}),
], ids=["declared", "bare"])
@pytest.mark.parametrize("reads, x", [(float, 1.0), (Text, "a")], ids=["a number", "text"])
def test_what_needs_no_change_is_not_copied(engine, declared, value, reads, x):
    got = flow(returning(value, declared, reads), name="p").compile(engine).run({"x": x})["f"]
    # The values inside: a bare dict of a step that reads text is itself rebuilt around them.
    assert (got is value) if declared is not dict else all(a is b for a, b in zip(got["reasons"], value["reasons"]))


class Item(TypedDict):
    name: str
    qty: float


@pytest.mark.parametrize("declared, value, want", [
    (list[Reason], lambda t: [{"code": t, "points": 1.5}], [{"code": "ab", "points": 1.5}]),
    (Loose, lambda t: {"part": [t]}, {"part": ["ab"]}),
    (list[Loose], lambda t: [{"part": {"a": t}}], [{"part": {"a": "ab"}}]),
    (dict, lambda t: {"why": Why(t, 5)}, {"why": Why("ab", 5)}),
    (list[Why], lambda t: [Why(t, 5)], [Why("ab", 5)]),
    (tuple[str, ...], lambda t: (t, "c"), ("ab", "c")),
    (list, lambda t: [{"a": [(t,)]}], [{"a": [("ab",)]}]),
], ids=["records", "an Any field", "a record's Any field", "a NamedTuple", "declared NamedTuples", "a tuple", "a list"])
@pytest.mark.parametrize("reads, x, text", [
    (Text, "ab", lambda x: x), (Columnar[Item], [{"name": "ab", "qty": 1.0}], lambda x: x.name[0]),
], ids=["Text", "Columnar"])
def test_text_a_step_read_is_a_str_wherever_it_puts_it(engine, reads, x, text, declared, value, want):
    exe = flow(returning(lambda x: value(text(x)), declared, reads), name="p").compile(engine)
    got = exe.run({"x": x})["f"]
    assert got == want and "Text" not in repr(got)
    assert "Text" not in repr(exe.run(pl.DataFrame({"x": [x]}))["f"].to_list())


def test_a_numpy_int_in_a_list_of_ints_is_a_python_one(engine):
    value = [np.int64(3), 4]
    got = flow(returning(value, list[int]), name="p").compile(engine).run({"x": 1.0})["f"]
    assert [type(x) for x in got] == [int, int] and got == value
