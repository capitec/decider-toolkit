"""`~` on a bool answers as CPython does in every engine, and a compiled engine says to write `not`."""
import warnings

import numpy as np
import polars as pl
import pytest
from numba import njit

from decikit.exceptions import FallbackWarning, StrictCompileError
from decikit.pipeline import ParamTable, param_table
from decikit.pipeline.steps import flow, helper
from decikit.pipeline._engine import Engine

ENGINES = ("interpreted", "stepped", "fused", "polars")


def flipped(flag: bool) -> int:
    return ~flag


def offer(blacklisted: bool) -> bool:
    return True if ~blacklisted else False


@pytest.mark.parametrize("engine", ENGINES)
def test_invert_of_a_bool_is_the_python_int_in_every_engine(engine):
    frame = pl.DataFrame({"flag": [True, False], "blacklisted": [True, False]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exe = flow(flipped, offer, name="p").compile(engine)
        out = exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)
        record = exe.run({"flag": True, "blacklisted": False})
    assert out["flipped"].to_list() == [-2, -1]
    assert out["offer"].to_list() == [True, True]
    assert (record["flipped"], record["offer"]) == (-2, True)


def test_a_compiled_engine_points_at_not():
    exe = flow(flipped, name="p").compile("fused")
    with pytest.warns(FallbackWarning, match="write `not x`"):
        exe.run({"flag": True})
    with pytest.raises(StrictCompileError, match="write `not x`"):
        Engine.resolve("fused")(strict_compile=True).bind(flow(flipped, name="p")).run({"flag": True})


@njit
def eligible(blacklisted):
    return ~blacklisted


def decide(blacklisted: bool) -> bool:
    return eligible(blacklisted)


@helper(signatures=[((bool,), int)])
def inverted(flag):
    return ~flag


def via_helper(flag: bool) -> int:
    return inverted(flag)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_users_own_njit_function_keeps_numbas_invert_in_every_engine(engine):
    exe = flow(decide, name="p").compile(engine)
    assert [exe.run({"blacklisted": b})["decide"] for b in (True, False)] == [False, True]


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_invert_of_a_bool_in_a_declared_helper_is_the_python_int_in_every_engine(engine):
    exe = flow(via_helper, name="p").compile(engine)
    assert [exe.run({"flag": b})["via_helper"] for b in (True, False)] == [-2, -1]


def test_plain_njit_code_keeps_numbas_invert():
    @njit
    def flip(flag):
        return ~flag

    assert (flip(True), flip(np.bool_(False))) == (False, True)


def flipped_with_table(flag: bool, bands: ParamTable = param_table({"cap": float}, default=[{"cap": 1.0}])) -> int:
    return ~flag


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_invert_of_a_bool_in_a_step_with_a_param_table_is_the_python_int_in_every_engine(engine):
    exe = flow(flipped_with_table, name="p").compile(engine)
    assert [exe.run({"flag": b})["flipped_with_table"] for b in (True, False)] == [-2, -1]
