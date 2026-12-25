"""DCD505: a step whose compiled answer visibly differs from Python's is reported, with the record that shows it."""
import ast
import math
from typing import TypedDict

import numpy as np
import pytest
from numba import njit

from decikit.lab import checks
from decikit.lab.checks import Severity
from decikit.lab.checks._builtin import _agreement, runtime
from decikit.pipeline import FusedEngine, flow, missing_as, param, step
from decikit.types import Columnar, Currency, Struct, Text


class Txn(TypedDict):
    amount: float | None
    code: str


class Person(TypedDict):
    age: int
    employed: bool


def run(*fns):
    return checks.run(flow(*fns, name="p"), ["mode_divergence"])


def compiles(fn):
    return not FusedEngine().bind(flow(fn, name="p")).fallbacks()


# A kernel answers these differently, and numba's typing cannot refuse them.
def adverse_count(arrears: int, judgments: int) -> int:
    return (not not arrears) + (not not judgments)


def remainder(n: int) -> int:
    return np.fmod(n, -3)


def middle(x: float) -> float:
    return np.median(np.array([x, 1.0, 2.0]))


def shifted(n: int) -> int:
    return n >> 64


def one_name_two_types(k: int) -> int:
    y = True if k > 1 else 2
    return len(str(y))


def mixed_lists(amount: Currency, x: float) -> bool:
    return [amount, x] == [x, amount]


def digits(n: int) -> int:
    return len(str(n + 999_999_999_999_999))


def in_a_lambda(x: float) -> float:
    return sum([y for y in map(lambda v: 1.0 if v in {12, 24} else 0.0, [x])])


def negative_power(n: int) -> float:
    return 10.0 * n ** -1


def zero_divisor(x: float, y: float) -> float:
    return np.sqrt(np.abs(x)) / y


WRONG = [adverse_count, remainder, middle, shifted, one_name_two_types, mixed_lists, digits, in_a_lambda, negative_power,
         zero_divisor]


@pytest.mark.parametrize("fn", WRONG, ids=lambda f: f.__name__)
def test_a_visible_difference_is_reported_with_the_record_and_both_answers(fn):
    assert compiles(fn)
    report = run(fn)
    (finding,) = report.findings
    assert finding.code == "DCD505" and finding.severity is Severity.ERROR and not report.ok
    assert finding.step.path == f"p/{fn.__name__}" and finding.file.endswith("test_mode_divergence.py") and finding.line
    arguments = fn.__code__.co_varnames[:fn.__code__.co_argcount]
    assert all(f"'{name}':" in finding.detail["record"] for name in arguments)
    assert finding.detail["compiled"] != finding.detail["python"]
    assert all(finding.detail[k] in finding.message for k in ("record", "python", "compiled"))


def test_the_record_and_both_answers_are_what_the_engines_give():
    detail = run(adverse_count).findings[0].detail
    record = ast.literal_eval(detail["record"])
    pipeline = flow(adverse_count, name="p")
    for engine, said in (("interpreted", "python"), ("fused", "compiled")):
        assert pipeline.compile(engine).run(record)["adverse_count"] == ast.literal_eval(detail[said])["adverse_count"]


# What the guide says to write instead.
def plain_bool(k: int) -> int:
    return bool(k) + 1


def int_of_a_float(x: float) -> int:
    return int(x)


def float_fmod(n: int) -> float:
    return np.fmod(float(n), -3)


def float_power(n: int, k: int) -> float:
    return float(n + 7) ** k


def small_shift(n: int) -> int:
    return n >> 63


def one_type(k: int) -> int:
    y = 1 if k > 1 else 2
    return len(str(y))


def guarded_median(x: float) -> float:
    a = np.array([x, 1.0, 2.0])
    return math.nan if np.isnan(a).any() else np.median(a)


def with_a_tolerance(x: float) -> bool:
    return abs(sum([x] * 10) - 10 * x) < 0.005


def float_members(x: float) -> bool:
    return x in {12.0, 24.0}


def item_by_item(a: float, b: int) -> bool:
    return a == b and b == a


def guarded_divisor(x: float, y: float) -> float:
    return np.sqrt(np.abs(x)) / y if y != 0 else 0.0


REWRITES = [plain_bool, int_of_a_float, float_fmod, float_power, small_shift, one_type, guarded_median, with_a_tolerance,
            float_members, item_by_item, guarded_divisor]


@pytest.mark.parametrize("fn", REWRITES, ids=lambda f: f.__name__)
def test_the_suggested_rewrites_compile_and_agree(fn):
    assert compiles(fn)
    report = run(fn)
    assert not report.findings and not report.skipped


def last_digit(x: float) -> float:
    return sum([x] * 10)


def refuses_negatives(n: int) -> int:
    if n < 0:
        raise ValueError("negative")
    return n


def never_ends_on_a_negative(n: int) -> int:
    while n:
        n >>= 1
    return n


@pytest.mark.parametrize("fn", [last_digit, refuses_negatives, never_ends_on_a_negative], ids=lambda f: f.__name__)
def test_a_last_digit_and_a_value_python_refuses_are_not_reported(fn):
    report = run(fn)
    assert not report.findings and not report.skipped


def test_a_step_that_runs_in_python_is_not_run_at_all():
    seen = []

    def touches_the_world(x: float) -> float:
        seen.append(x)
        return x

    report = run(touches_the_world)
    assert not seen and not report.findings and not report.skipped


# Each input type gets values: the same difference is found through every one of them.
def reads_columnar(txns: Columnar[Txn]) -> int:
    return not not len(txns.amount)


def reads_optional_columnar(txns: Columnar[Txn] | None) -> int:
    return 0 if txns is None else not not len(txns.amount)


def reads_item_text(txns: Columnar[Txn]) -> int:
    hits = 0
    for j in range(len(txns.code)):
        hits += txns.code[j] == "GOV"
    return not not (2 * hits)


def reads_struct(person: Struct[Person]) -> int:
    return not not person["age"]


def reads_text(employer: Text) -> int:
    return not not len(employer)


def reads_money(amount: Currency) -> int:
    return not not int(amount)


def reads_optional(k: int | None) -> int:
    return 0 if k is None else not not k


def reads_filled(k: int = missing_as(3)) -> int:
    return not not k


LIMIT = 620


def compares_with_a_module_constant(score: int) -> int:
    return not not score if score > LIMIT else 0


@pytest.mark.parametrize("fn", [reads_columnar, reads_optional_columnar, reads_item_text, reads_struct, reads_text, reads_money,
                                reads_optional, reads_filled, compares_with_a_module_constant], ids=lambda f: f.__name__)
def test_every_input_type_a_kernel_takes_gets_values(fn):
    assert len(run(fn).findings) == 1


def test_a_step_that_changes_its_input_gets_a_fresh_record_for_each_run():
    def birthday(person: Struct[Person]) -> int:
        person["age"] = person["age"] + 1
        return person["age"]

    assert compiles(birthday) and not run(birthday).findings


def test_a_step_it_cannot_test_is_listed_with_the_reason():
    def card_rate(x: float, rate: float = param(required=True)) -> float:
        return x * rate

    report = run(card_rate)
    assert not report.findings
    assert [s.check for s in report.skipped] == ["mode_divergence"]
    assert "p/card_rate: Python refuses every value made for it" in report.skipped[0].reason
    assert "'rate' is required" in report.skipped[0].reason


@njit
def scaled(x, by):
    return x * by


def test_numba_compiling_a_function_the_step_calls_does_not_count_as_the_step_running_long(monkeypatch):
    def calls_it(k: int) -> int:
        return scaled(k, 2)     # the kernel compiles it for the literal 2, so Python's call compiles it again

    monkeypatch.setattr(_agreement, "MAX_LINES", 5_000)
    report = run(calls_it)
    assert not report.findings and not report.skipped


def test_a_step_used_twice_is_compared_once_and_a_changed_param_again(monkeypatch):
    def cut(x: float, at: float = param(1.0)) -> float:
        return x - at

    compared = []
    monkeypatch.setattr(runtime, "first_difference", lambda node: compared.append(node.params[0].default))
    twice = step(output="y")(cut)
    checks.run(flow(flow(twice, name="a"), flow(twice, name="b"), flow(twice.with_defaults(at=2.0), name="c"), name="p"),
               ["mode_divergence"])
    assert sorted(compared) == [1.0, 2.0]


@pytest.mark.parametrize("name", ["mode_divergence", "DCD505"])
def test_a_finding_is_suppressed_by_alias_or_code(name):
    report = run(step(output="n", suppress_checks=[name])(adverse_count))
    assert [f.suppressed.name for f in report.findings] == [name] and report.ok
