"""DCD505: a step whose compiled answer visibly differs from Python's is reported, with the record that shows it."""
import ast
import math
from decimal import Decimal
from typing import TypedDict

import numpy as np
import pytest
from numba import njit

from decikit.lab import checks
from decikit.lab.checks import Severity
from decikit.lab.checks._builtin import _agreement, runtime
from decikit.pipeline import FusedEngine, each, flow, missing_as, param, step
from decikit.types import Columnar, Currency, Struct, Text


class Txn(TypedDict):
    amount: float | None
    code: str


class Person(TypedDict):
    age: int
    employed: bool


def run(*fns, params=None):
    return checks.run(flow(*fns, name="p"), ["mode_divergence"], params=params)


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


def lowest(a: float, b: float, c: float) -> float:
    return sorted([a, b, c])[0]


def found_by_identity(x: float) -> bool:
    return x in [x, 1.0]


WRONG = [adverse_count, remainder, middle, shifted, one_name_two_types, mixed_lists, digits, in_a_lambda, negative_power,
         zero_divisor, lowest, found_by_identity]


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


def sorted_array(a: float, b: float, c: float) -> float:
    return np.sort(np.array([a, b, c]))[0]


def nan_tested(x: float) -> bool:
    return math.isnan(x) or x in [x, 1.0]


REWRITES = [plain_bool, int_of_a_float, float_fmod, float_power, small_shift, one_type, guarded_median, with_a_tolerance,
            float_members, item_by_item, guarded_divisor, sorted_array, nan_tested]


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


def gated(k: int, on: int = param(0)) -> int:
    return not not k if on else 0


def gated_by_shared(k: int, on: int = param(0, shared_key="switch")) -> int:
    return not not k if on else 0


def needs_a_factor(k: int, by: int = param(required=True)) -> int:
    return (not not k) * by


def past_a_limit(k: int, limit: int = param(10)) -> int:
    return not not k if k > limit else 0


def past_an_amount(amount: Currency, k: int, limit: Currency = param(Currency(5))) -> int:
    return not not k if amount > limit else 0


@pytest.mark.parametrize("fn, params", [
    (gated, {"p": {"gated": {"on": 1}}}), (gated_by_shared, {"shared": {"switch": 1}}),
    (needs_a_factor, {"p": {"needs_a_factor": {"by": 1}}}), (past_a_limit, {"p": {"past_a_limit": {"limit": 5_000}}}),
    (past_an_amount, {"p": {"past_an_amount": {"limit": "5000.00"}}}),
], ids=lambda v: getattr(v, "__name__", ""))
def test_the_params_document_reaches_the_step_and_its_values_make_records(fn, params):
    def other(k: int, z: float = param(1.0)) -> float:
        return k * z

    params = {**params, "p": {"other": {"z": 2.0}, **params.get("p", {})}}
    (finding,) = run(fn, other, params=params).findings
    record = eval(finding.detail["record"], {"Decimal": Decimal})
    assert flow(fn, other, name="p").compile("fused").run(record, params)[fn.__name__] == record["k"] != 1


def test_a_plain_function_takes_params_too():
    assert len(checks.run(gated, ["mode_divergence"], params={"gated": {"on": 1}}).findings) == 1


def test_a_step_inside_an_each_takes_its_params_from_the_entry_of_the_each():
    def plain(k: int, z: int = param(1)) -> int:
        return k * z

    body = flow(gated, plain, name="body")
    params = {"p": {"items": {"on": 1, "z": 2}}}
    assert not run(each("items", body)).findings
    (finding,) = run(each("items", body), params=params).findings
    assert finding.step.path == "p/items/body/gated"
    items = [ast.literal_eval(finding.detail["record"])]
    assert flow(each("items", body), name="p").compile("interpreted").run({"items": items}, params)["items"][0]["gated"] == 1


@pytest.mark.parametrize("params, said", [
    ({"p": {"gated": {"onn": 1}}}, "unknown param 'onn'; did you mean 'on'?"), ({"p": {"gate": {"on": 1}}}, "Did you mean 'p/gated'?"),
    ({"p": {"gated": {"on": "yes"}}}, "param 'on'"),
])
def test_a_params_document_the_pipeline_refuses_skips_the_check_with_the_reason(params, said):
    report = run(gated, params=params)
    assert not report.findings
    assert [s.check for s in report.skipped] == ["mode_divergence"]
    assert report.skipped[0].reason.startswith("the pipeline refuses the params document: ") and said in report.skipped[0].reason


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
    monkeypatch.setattr(runtime, "first_difference", lambda node, given: compared.append(given.get("at", node.params[0].default)))
    twice = step(output="y")(cut)
    pipeline = flow(flow(twice, name="a"), flow(twice, name="b"), flow(twice.with_defaults(at=2.0), name="c"), name="p")
    checks.run(pipeline, ["mode_divergence"])
    assert compared == [1.0, 2.0]
    checks.run(pipeline, ["mode_divergence"], params={"p": {"b": {"cut": {"at": 3.0}}}})
    assert compared == [1.0, 2.0, 1.0, 3.0, 2.0]


@pytest.mark.parametrize("name", ["mode_divergence", "DCD505"])
def test_a_finding_is_suppressed_by_alias_or_code(name):
    report = run(step(output="n", suppress_checks=[name])(adverse_count))
    assert [f.suppressed.name for f in report.findings] == [name] and report.ok
