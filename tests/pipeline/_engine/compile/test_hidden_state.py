"""`hidden_state` lists the objects a step reads that a config document, a diff or a kernel cannot see."""
import datetime
import enum
import importlib
import math
import statistics
import types
from decimal import Decimal
from typing import TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.pipeline import FusedEngine, missing_as
from decikit.pipeline.steps import flow, step
from decikit.pipeline._engine.compile import fingerprint, hidden_state
from decikit.types import Columnar

fp = importlib.import_module("decikit.pipeline._engine.compile.fingerprint")


class Register:
    limit = 3.0


class Tier(enum.Enum):
    GOLD = 1


REGISTER = Register()
RATES = {"gold": 1.0}
CODES = (1, 2)
NAMES = frozenset({"a"})
WHEN = datetime.date(2024, 1, 1)
MONEY = Decimal("1.5")
ARRAY = np.arange(3.0)
FRAME = pl.DataFrame({"a": [1]})
HELPERS = types.ModuleType("helpers")
HELPERS.LIMIT, HELPERS.SHARED = 5.0, Register()


def reads_a_global_object(x: float) -> float:
    return x + REGISTER.limit


def reads_a_dict(x: float) -> float:
    return x + RATES["gold"]


def reads_data(x: float) -> float:
    return x + CODES[0] + len(NAMES) + WHEN.year + float(MONEY) + ARRAY[0] + FRAME.height + Tier.GOLD.value + abs(x)


def reads_a_library(x: float) -> float:
    return statistics.mean([x, 1.0])


def reads_module_data(x: float) -> float:
    return x + HELPERS.LIMIT


def reads_a_module_object(x: float) -> float:
    return x + HELPERS.SHARED.limit


def closing_over(register):
    def capped(x: float) -> float:
        return min(x, register.limit)

    return capped


def test_a_global_object_is_named_with_its_class_and_where_it_is_read():
    [(name, kind, type_name, site)] = hidden_state(reads_a_global_object)
    assert (name, kind, type_name) == ("REGISTER", "object", "Register")
    assert site.startswith("module global in ") and site.endswith(f"test_hidden_state.py:{reads_a_global_object.__code__.co_firstlineno}")


def test_a_closure_variable_is_named_with_the_function_that_closes_over_it():
    [(name, kind, type_name, site)] = hidden_state(closing_over(Register()))
    assert (name, kind, type_name) == ("register", "object", "Register")
    assert site.startswith("closure variable of closing_over.<locals>.capped, ")


def test_a_dict_global_is_flagged_as_a_container():
    assert [h[:3] for h in hidden_state(reads_a_dict)] == [("RATES", "container", "dict")]


def test_a_dict_of_objects_is_one_finding_not_one_per_object():
    holder = {"a": Register(), "b": Register()}

    def step_(x: float) -> float:
        return x + len(holder)

    assert [h[:3] for h in hidden_state(step_)] == [("holder", "container", "dict")]


def test_an_object_after_a_function_in_the_same_container_keeps_the_containers_name():
    pair = (reads_data, Register())

    def step_(x: float) -> float:
        return x + len(pair)

    assert [h[:3] for h in hidden_state(step_)] == [("pair", "object", "Register")]


def test_what_a_decikit_helper_reads_is_not_reported_against_the_step_calling_it():
    namespace = {"REGISTRY": Register()}
    exec(compile("def helper(x):\n    return REGISTRY.limit + x\n", fp.__file__, "exec"), namespace)
    helper = namespace["helper"]

    def step_(x: float) -> float:
        return helper(x)

    assert hidden_state(helper) == [] and hidden_state(step_) == []
    with pytest.raises(ValueError, match="Register"):
        fingerprint(step_)  # the key still sees it


def test_values_functions_modules_enums_arrays_and_frames_are_not_hidden_state():
    assert hidden_state(reads_data) == []
    assert hidden_state(reads_a_library) == []


def test_a_module_attribute_read_as_module_dot_name_is_named_that_way():
    assert hidden_state(reads_module_data) == []
    assert [h[:3] for h in hidden_state(reads_a_module_object)] == [("HELPERS.SHARED", "object", "Register")]


def test_the_declared_default_of_a_step_this_one_calls_is_keyed_but_not_hidden_state():
    def caller(fill):
        @step
        def total(amounts: list[float] = missing_as(fill)) -> float:
            return sum(amounts)

        def doubled(x: float) -> float:
            return total() * x
        return doubled

    assert hidden_state(caller([])) == []
    assert fingerprint(caller([])) == fingerprint(caller([])) != fingerprint(caller([1.0]))


def test_a_step_held_in_a_closure_is_not_hidden_state():
    inner = step(reads_data)

    def outer(x: float) -> float:
        return x + (inner is None)

    assert hidden_state(outer) == []


@pytest.mark.parametrize("fn, hidden", [
    (reads_a_global_object, True), (closing_over(Register()), True), (reads_a_module_object, True),
    (reads_data, False), (reads_a_library, False), (reads_module_data, False),
], ids=lambda v: getattr(v, "__name__", v))
def test_it_flags_a_step_exactly_when_it_has_no_key(fn, hidden):
    def has_no_key():
        try:
            fingerprint(fn)
        except ValueError:
            return True
        return False

    assert bool(hidden_state(fn)) == has_no_key() == hidden


class Item(TypedDict):
    amount: float


amount = log = Register()  # names the steps below use only as attributes
LENDING = types.ModuleType("lending")
LENDING.CAP, LENDING.log = 5.0, Register()


def reads_a_field_named_like_a_global(items: Columnar[Item]) -> float:
    return items.amount[0] + 1.0


def calls_a_library_function_named_like_a_global(x: float) -> float:
    return math.log(x)


def reads_a_module_with_an_object_of_that_name(x: float) -> float:
    return math.exp(x) + LENDING.CAP + sum([math.log(v) for v in (x, 2.0)])


@pytest.mark.parametrize("fn, record, answer", [
    (reads_a_field_named_like_a_global, {"items": [{"amount": 2.0}]}, 3.0),
    (calls_a_library_function_named_like_a_global, {"x": 1.0}, 0.0),
    (reads_a_module_with_an_object_of_that_name, {"x": 1.0}, math.e + 5.0 + math.log(2.0)),
], ids=lambda v: getattr(v, "__name__", None))
def test_an_attribute_that_shares_its_name_with_an_object_is_not_a_read_of_it(fn, record, answer):
    assert hidden_state(fn) == []
    exe = FusedEngine(strict_compile=True).bind(flow(fn, name="p"))
    assert exe.run(record)[fn.__name__] == pytest.approx(answer) and exe.fallbacks() == {}


@pytest.mark.parametrize("body", ["mod = LENDING\n    return x + mod.log.limit", "return x + PKG.lending.log.limit"])
def test_an_object_reached_through_a_renamed_or_nested_module_is_still_seen(body):
    namespace = {"LENDING": LENDING, "PKG": types.ModuleType("pkg")}
    namespace["PKG"].lending = LENDING
    exec(f"def rule(x: float) -> float:\n    {body}\n", namespace)
    assert [h[2] for h in hidden_state(namespace["rule"])] == ["Register"]
