"""A number a list, set or dict cannot hold unchanged answers as in Python in every engine, never cut to its type."""
from typing import TypedDict

import numpy as np
import polars as pl
import pytest
from numba import njit

from decikit.exceptions import FallbackWarning, StrictCompileError
from decikit.pipeline import ParamTable, flow, param_table
from decikit.pipeline._engine import Engine
from decikit.pipeline.steps import helper
from decikit.types import Columnar

ENGINES = ("interpreted", "stepped", "fused", "polars")


class Txn(TypedDict):
    amount: float
    bucket: int


def total_per_bucket(txns: Columnar[Txn]) -> float:
    totals = [0] * 3
    for j in range(len(txns.amount)):
        totals[txns.bucket[j]] += txns.amount[j]
    return totals[0]


def assigned(x: float) -> float:
    xs = [0, 0]
    xs[1] = x
    return xs[1]


def joined(x: float) -> float:
    xs = [0]
    xs += [x]
    return xs[1]


def assigned_pair(x: float) -> float:
    pairs = [(0, 0.0)] * 2
    pairs[1] = (x, 1.0)
    return pairs[1][0]


def counted(n: int) -> int:
    seen = [False] * 2
    seen[1] += n
    seen[1] += n
    return seen[1]


def pair_in_set(x: float) -> bool:
    return (x, 1) in {(12, 1), (24, 1)}


def number_in_bool_set(n: int) -> bool:
    return n in {True}


def rate_of_pair(x: float) -> float:
    return {(12, 1): 0.1, (24, 1): 0.2}.get((x, 1), 0.0)


def pair_in_dict(x: float) -> bool:
    return (x, 1) in {(12, 1): 0.1}


def item_of_pair(x: float) -> float:
    rates = {(12, 1): 0.1, (12.5, 1): 0.3}
    return rates[(x, 1)]


def pair_stored_in_dict(x: float) -> float:
    pairs = {1: (0, 0)}
    pairs[1] = (x, 1)
    return pairs[1][0]


def number_stored_in_bool_dict(n: int) -> int:
    d = {1: False}
    d[1] = n
    return d[1]


CUT = [
    (assigned, {"x": 2.75}, 2.75),
    (joined, {"x": 2.75}, 2.75),
    (assigned_pair, {"x": 2.75}, 2.75),
    (counted, {"n": 5}, 10),
    (pair_in_set, {"x": 12.9}, False),
    (number_in_bool_set, {"n": 5}, False),
    (rate_of_pair, {"x": 12.9}, 0.0),
    (pair_in_dict, {"x": 12.9}, False),
    (item_of_pair, {"x": 12.0}, 0.1),
    (pair_stored_in_dict, {"x": 2.75}, 2.75),
    (number_stored_in_bool_dict, {"n": 5}, 5),
    (total_per_bucket, {"txns": [{"amount": 0.75, "bucket": 0}, {"amount": 0.75, "bucket": 0}]}, 1.5),
]


def answers(step, engine, record):
    exe = flow(step, name="p").compile(engine)
    frame = pl.DataFrame([record] * 3)
    out = exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)
    return [exe.run(record)[step.__name__], *out[step.__name__].to_list()]


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("step, record, expected", CUT, ids=lambda v: getattr(v, "__name__", ""))
def test_a_container_keeps_the_number_a_step_stores_or_looks_up(step, record, expected, engine):
    assert answers(step, engine, record) == [expected] * 4


def test_a_compiled_engine_says_how_to_build_the_list():
    exe = flow(assigned, name="p").compile("fused")
    with pytest.warns(FallbackWarning, match=r"\[0\.0\] \* n"):
        exe.run({"x": 2.75})
    with pytest.raises(StrictCompileError, match=r"\[0\.0\] \* n"):
        Engine.resolve("fused")(strict_compile=True).bind(flow(assigned, name="p")).run({"x": 2.75})


CAPS = [{"cap": 1.0}, {"cap": 2.0}]


def total_per_band(x: float, bands: ParamTable = param_table({"cap": float}, default=CAPS)) -> float:
    totals = [0] * 2
    for j in range(len(bands.cap)):
        totals[j] += x * bands.cap[j]
    return totals[0] + totals[1]


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_step_with_a_param_table_falls_back_on_first_use(engine):
    assert answers(total_per_band, engine, {"x": 0.75}) == [2.25] * 4


@pytest.mark.filterwarnings("error::decikit.exceptions.FallbackWarning")
def test_a_list_that_holds_its_values_still_compiles():
    def kept(x: float, n: int, flag: bool) -> float:
        floats, ints, pairs = [0.0] * 2, [0] * 2, [(0, 0.0)] * 2
        floats[1] = n
        floats[0] += x
        ints[1] = flag
        ints[0] += n
        pairs[1] = (n, x)
        rates = {(12, 1): 0.5}
        return sum(floats) + sum(ints) + pairs[1][1] + rates.get((n, 1), 0.0)

    record = {"x": 2.5, "n": 12, "flag": True}
    for engine in ENGINES:
        assert answers(kept, engine, record) == [kept(**record)] * 4


def is_term(term: float) -> bool:
    return term in {-1, 0, 12, 2**53}


def is_not_term(term: float) -> bool:
    return term not in {-1, 0, 12, 2**53}


def is_optional_term(term: float | None) -> bool:
    return term in {-1, 0, 12, 2**53}


TERMS = [12.0, 12.9, 11.999999999999998, -0.0, 0.4, -1.0, -1.5, 2.0**53, 2.0**63, -2.0**63, 1e300,
         float("inf"), float("-inf"), float("nan")]


@pytest.mark.filterwarnings("error::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_float_is_in_an_int_set_only_when_it_equals_a_member(engine):
    steps, terms = (is_term, is_not_term, is_optional_term), TERMS + [13.0]
    exe = flow(*steps, name="p").compile(engine)
    frame = pl.DataFrame({"term": terms})
    out = exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)
    for step in steps:
        expected = [step(t) for t in terms]
        assert out[step.__name__].to_list() == expected
        assert [exe.run({"term": t})[step.__name__] for t in terms] == expected


@pytest.mark.filterwarnings("error::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_null_is_not_in_an_int_set(engine):
    exe = flow(is_optional_term, name="p").compile(engine)
    frame = pl.DataFrame({"term": [12.0, None, 12.9]})
    out = exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)
    assert out["is_optional_term"].to_list() == [True, False, False]
    assert exe.run({"term": None})["is_optional_term"] is False


@helper(signatures=[((float,), float)])
def stored(x):
    xs = [0]
    xs[0] = x
    return xs[0]


def via_helper(x: float) -> float:
    return stored(x)


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_declared_helper_keeps_the_float_it_stores(engine):
    assert answers(via_helper, engine, {"x": 2.75}) == [2.75] * 4


@njit
def cut(x):
    xs = [0]
    xs[0] = x
    return xs[0]


def via_njit(x: float) -> float:
    return cut(x)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_users_own_njit_function_keeps_numbas_int_list_in_every_engine(engine):
    assert answers(via_njit, engine, {"x": 2.75}) == [2.0] * 4


def test_an_int_array_is_cut_as_numpy_cuts_it():
    def stored_in_array(x: float) -> float:
        xs = np.zeros(2, dtype=np.int64)
        xs[1] = x
        return xs[1]

    for engine in ENGINES:
        assert answers(stored_in_array, engine, {"x": 2.75}) == [2.0] * 4
