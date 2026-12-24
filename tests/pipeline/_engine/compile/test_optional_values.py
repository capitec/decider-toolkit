"""A `T | None` value that is None compares, negates and tests in every engine as it does in Python."""
import math

import polars as pl
import pytest

from decikit.pipeline.steps import flow
from decikit.types import Text
from decikit.types.decimal import Currency

ENGINES = ("interpreted", "stepped", "fused", "polars")


def is_true(flag: bool | None) -> bool: return flag is True
def is_false(flag: bool | None) -> bool: return flag is False
def is_not_true(flag: bool | None) -> bool: return flag is not True
def same_flag(flag: bool | None, other: bool | None) -> bool: return flag is other
def other_flag(flag: bool | None, other: bool | None) -> bool: return flag is not other
def unset(flag: bool | None) -> bool: return flag is None
def not_flag(flag: bool | None) -> bool: return not flag
def if_flag(flag: bool | None) -> float: return 1.0 if flag else 2.0
def either(flag: bool | None, other: bool | None) -> bool: return bool(flag or other)
def both(flag: bool | None, other: bool | None) -> bool: return bool(flag and other)
def minus_flag(flag: bool | None) -> int: return 0 if flag is None else -flag


def is_one(grade: int | None) -> bool: return grade == 1
def not_one(grade: int | None) -> bool: return 1 != grade
def in_tuple(grade: int | None) -> bool: return grade in (1, 2)
def not_in_tuple(grade: int | None) -> bool: return grade not in (1, 2)
def in_list(grade: int | None) -> bool: return grade in [1, 2]
def in_set(grade: int | None) -> bool: return grade in {1, 2}
def in_dict(grade: int | None) -> bool: return grade in {1: 0.5}
def in_range(grade: int | None) -> bool: return grade in range(1, 3)
def grade_or(grade: int | None) -> int: return grade or 7
def pair(grade: int | None) -> bool: return (grade, 1) == (1, 1)


def in_seen(grade: int | None, last: int | None, before: int | None) -> bool:
    seen = [last, before]
    return grade in seen


def not_in_seen(grade: int | None, last: int | None, before: int | None) -> bool:
    seen = [last, before]
    return grade not in seen


def in_appended(grade: int | None, last: int | None) -> bool:
    seen = [last]
    seen.append(None)
    return grade in seen


def in_named_list(grade: int | None) -> bool:
    known = [1, 2]
    return grade in known


def fee_in_paid(fee: Currency | None, paid: Currency | None, owed: Currency | None) -> bool:
    amounts = [paid, owed]
    return fee in amounts


def fee_not_in_paid(fee: Currency | None, paid: Currency | None, owed: Currency | None) -> bool:
    amounts = [paid, owed]
    return fee not in amounts


def is_rate(rate: float | None) -> bool: return rate == 1.5
def not_rate(rate: float | None) -> bool: return rate != 1.5
def if_rate(rate: float | None) -> float: return 1.0 if rate else 2.0
def not_any_rate(rate: float | None) -> bool: return not rate
def rate_is_grade(rate: float | None, grade: int | None) -> bool: return rate == grade


def is_fee(fee: Currency | None) -> bool: return fee == Currency(1)
def not_fee(fee: Currency | None) -> bool: return fee != 1
def fee_is_text(fee: Currency | None) -> bool: return fee == "1"
def fee_in(fee: Currency | None) -> bool: return fee in (1, 2)
def if_fee(fee: Currency | None) -> float: return 1.0 if fee else 2.0
def no_fee(fee: Currency | None) -> bool: return not fee


STEPS = (is_true, is_false, is_not_true, same_flag, other_flag, unset, not_flag, if_flag, either, both, minus_flag,
         is_one, not_one, in_tuple, not_in_tuple, in_list, in_set, in_dict, in_range, grade_or, pair,
         in_seen, not_in_seen, in_appended, in_named_list, fee_in_paid, fee_not_in_paid,
         is_rate, not_rate, if_rate, not_any_rate, rate_is_grade, is_fee, not_fee, fee_is_text, fee_in, if_fee, no_fee)
ROWS = {
    "flag": [None, None, None, True, True, False, False],
    "other": [None, True, False, True, None, False, None],
    "grade": [None, 0, 1, 2, 3, None, 1],
    "last": [None, 1, 1, None, 1, 1, None],
    "before": [3, None, 2, 2, 2, 2, 2],
    "rate": [None, 0.0, 1.5, 2.0, math.nan, None, 1.0],
    "fee": [None, "0", "1", "1.5", "2", None, "1"],
    "paid": [None, "1", "1", None, "1", "1", None],
    "owed": ["3", None, "2", "1.5", "2.5", "2", "2"],
}
MONEY = ("fee", "paid", "owed")
FRAME = pl.DataFrame(ROWS).with_columns(pl.col(*MONEY).cast(pl.Decimal(38, 4)))


def _expected(step):
    names = step.__code__.co_varnames[:step.__code__.co_argcount]
    values = ROWS | {name: [None if v is None else Currency(v) for v in ROWS[name]] for name in MONEY}
    return [step(*args) for args in zip(*(values[n] for n in names))]


def _run(exe, engine, frame):
    return exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)


@pytest.mark.parametrize("engine", ENGINES)
def test_an_optional_answers_as_python_in_a_frame_and_a_record(engine):
    exe = flow(*STEPS, name="p").compile(engine)
    out = _run(exe, engine, FRAME)
    records = [exe.run(row) for row in pl.DataFrame(ROWS).to_dicts()]
    for step in STEPS:
        name, want = step.__name__, _expected(step)
        assert out[name].to_list() == want, name
        assert [r[name] for r in records] == want, name
    if engine != "interpreted":
        assert not exe.fallbacks()


def built_text(name: Text | None, listed: bool) -> bool:
    kept = name if listed else None
    return kept == "GOV"


def built_other_text(name: Text | None, listed: bool) -> bool:
    kept = name if listed else None
    return kept != "GOV"


def built_str(listed: bool) -> bool:
    tier = "gold" if listed else None
    return tier != "gold"


def built_tuple(listed: bool) -> bool:
    band = (3.0, 2.0) if listed else None
    return band == (3.0, 2.0)


def built_list(listed: bool) -> float:
    found = [1.5] if listed else None
    return found[0] if found else 0.0


BUILT = (built_text, built_other_text, built_str, built_tuple, built_list)


def text_in_tuple(name: Text | None, listed: bool) -> bool:
    kept = name if listed else None
    return kept in ("GOV", "BANK")


def text_in_list(name: Text | None, listed: bool) -> bool:
    kept = name if listed else None
    return kept not in ["GOV", "BANK"]


NAMES = {"name": ["GOV", "X", None, "GOV", "BANK"], "listed": [True, True, True, False, True]}


def _named(step):
    names = [NAMES[n] for n in step.__code__.co_varnames[:step.__code__.co_argcount]]
    return [step(*args) for args in zip(*names)]


@pytest.mark.parametrize("engine", ENGINES)
def test_an_optional_built_inside_a_step_answers_as_python(engine):
    exe = flow(*BUILT, name="p").compile(engine)
    out = _run(exe, engine, pl.DataFrame(NAMES))
    assert {s.__name__: out[s.__name__].to_list() for s in BUILT} == {s.__name__: _named(s) for s in BUILT}
    if engine != "interpreted":
        assert not exe.fallbacks()


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("step", [text_in_tuple, text_in_list])
def test_an_optional_text_looked_up_in_a_collection_runs_in_python(step, engine):
    exe = flow(step, name="p").compile(engine)
    assert _run(exe, engine, pl.DataFrame(NAMES))[step.__name__].to_list() == _named(step)
    if engine != "interpreted":
        assert "a Text that can be None" in exe.fallbacks()[f"p/{step.__name__}"]


def above(grade: int | None) -> bool: return grade > 1
def plus(rate: float | None) -> float: return rate + 1.0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("step", [above, plus])
def test_order_and_arithmetic_on_none_still_raise_type_error(step, engine):
    with pytest.raises(TypeError):
        flow(step, name="p").compile(engine).run({"grade": None, "rate": None})
