"""`~` on a bool answers as CPython does in every engine, and a compiled engine says to write `not`."""
import warnings

import polars as pl
import pytest

from decikit.exceptions import FallbackWarning, StrictCompileError
from decikit.pipeline.steps import flow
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
