"""A function, class or module a step reaches twice is keyed by which one it was, not only as one met before."""
from __future__ import annotations

import collections
import types

import polars as pl
import pytest

from decikit.pipeline import flow, helper
from decikit.pipeline._engine.compile import fingerprint

ENGINES = ("interpreted", "stepped", "fused", "polars")
FLOATS = [((float,), float)]


@helper(signatures=FLOATS)
def flat(x):
    return x


@helper(signatures=FLOATS)
def steep(x):
    return x * 10.0


def low(x):
    return "low"


def high(x):
    return "high"


def tiered(first, second, third):
    def tier(x: float) -> float:
        return first(x) if x < 1.0 else second(x) if x < 2.0 else third(x)

    return tier


def labelled(first, second, third):  # a str output runs in Python on every engine
    def tier(x: float) -> str:
        return first(x) if x < 1.0 else second(x) if x < 2.0 else third(x)

    return tier


def aliased(third):
    source = "def tier(x: float) -> float:\n    return a(x) if x < 1.0 else b(x) if x < 2.0 else c(x)\n"
    namespace = {"a": flat, "b": steep, "c": third}
    exec(source, namespace)
    return namespace["tier"]


def keys(make, first, second):
    return [fingerprint(make(first, second, third), strict=True) for third in (first, second)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("steps, expected", [
    ([tiered(flat, steep, flat), tiered(flat, steep, steep)], [[0.5, 15.0, 5.0], [0.5, 15.0, 50.0]]),
    ([aliased(flat), aliased(steep)], [[0.5, 15.0, 5.0], [0.5, 15.0, 50.0]]),
    ([labelled(low, high, low), labelled(low, high, high)], [["low", "high", "low"], ["low", "high", "high"]]),
], ids=["closure", "global", "python"])
@pytest.mark.filterwarnings("ignore")
def test_steps_calling_the_same_functions_in_another_arrangement_each_run_their_own(engine, steps, expected):
    rows = [0.5, 1.5, 5.0]
    for step, want in zip(steps, expected):
        exe = flow(step, name="p").compile(engine)
        assert exe.run(pl.DataFrame({"x": rows}))["tier"].to_list() == want
        assert [exe.run({"x": x})["tier"] for x in rows] == want


def test_a_repeated_function_is_told_apart_after_a_container_was_walked():
    def make(first, second, third):
        return tiered((first, second), second, third)

    assert len(set(keys(make, flat, steep))) == 2


def test_a_repeated_class_is_told_apart_from_another_of_the_same_name():
    def limits(fields):
        return collections.namedtuple("Limits", fields)

    assert len(set(keys(tiered, limits("floor cap"), limits("cap floor")))) == 2


def test_a_repeated_module_is_told_apart_from_another_of_the_same_name():
    def rates(value):
        module = types.ModuleType("rates")
        module.RATE = value
        return module

    def make(first, second, third):
        def total(x: float) -> float:
            return x * (first.RATE + 10.0 * second.RATE + 100.0 * third.RATE)

        return total

    assert len(set(keys(make, rates(1.0), rates(2.0)))) == 2


def test_the_same_arrangement_of_equal_functions_keeps_one_key():
    def pair():
        def one(x):
            return other(x - 1.0) if x > 0.0 else x

        def other(x):
            return one(x - 2.0) if x > 0.0 else x * 2.0

        return one, other

    assert keys(tiered, *pair()) == keys(tiered, *pair())
