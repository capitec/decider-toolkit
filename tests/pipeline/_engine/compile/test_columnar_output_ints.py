"""An int or bool field of a compiled `Columnar[Item]` output keeps its exact value, as interpreted returns it."""
from typing import TypedDict

import polars as pl
import pytest

from decikit.pipeline.steps import flow, step
from decikit.types import Columnar


class Item(TypedDict):
    code: int
    flag: bool
    rate: float


@step(output="rows")
def make(n: int) -> Columnar[Item]:
    return [(n + 2**60, True, 0.5), (-n - 2**60, False, 1.5)]


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
def test_int_field_above_2_53_is_exact(engine):
    rows = flow(make).run(pl.DataFrame({"n": [1, 2]}), engine=engine)["rows"].to_list()
    assert rows == [[{"code": n + 2**60, "flag": True, "rate": 0.5},
                     {"code": -n - 2**60, "flag": False, "rate": 1.5}] for n in (1, 2)]
