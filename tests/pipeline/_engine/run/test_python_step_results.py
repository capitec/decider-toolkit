"""What a step running in Python returns is stored, or refused by name and row, the same in every engine."""
from __future__ import annotations

from decimal import Decimal as D

import polars as pl
import pytest

from decikit.exceptions import NotIntegralError
from decikit.pipeline.steps import allow_fallback, branch, flow, step
from decikit.types.decimal import Currency

ENGINES = ("interpreted", "stepped", "fused")
pytestmark = pytest.mark.parametrize("engine", ENGINES)


@pytest.mark.parametrize("returned, error, said", [
    ((1, 2, 3), ValueError, "returned 3 values per row, but declares 2 outputs"),
    ((1,), ValueError, "returned 1 values per row, but declares 2 outputs"),
    (None, TypeError, "NoneType"),
])
def test_two_outputs_take_two_values(engine, returned, error, said):
    @allow_fallback
    @step(outputs=["a", "b"])
    def two(xs: list) -> tuple[int, int]:
        return returned

    with pytest.raises(error, match=said) as e:
        flow(two, name="p").compile(engine).run({"xs": []})
    assert e.value.__notes__ == ["in step p/two, row 0"]


@pytest.mark.parametrize("declared, value, error, said", [
    (int, D("7.5"), NotIntegralError, r"int but got Decimal\('7.5'\): a float must be a whole number"),
    (int, 2**63, OverflowError, "int but got int 9223372036854775808, which does not fit an int64"),
    (float, 10**400, OverflowError, "float but got int 10+, which does not fit a float64"),
    (int, "7", TypeError, "int but got str '7'; convert it"),
    (Currency, 0.5, TypeError, "Currency but got float 0.5; convert it"),
    (Currency, 10**15, OverflowError, "Currency but got int 1000000000000000, which does not fit an int64"),
    (str, 7, TypeError, "str but got int 7; convert it"),
], ids=str)
def test_a_value_the_declared_type_cannot_hold_names_the_step_and_the_row_inside_a_branch(engine, declared, value, error, said):
    def bad(xs: list) -> object:
        return value

    def fine(xs: list) -> object:
        return None

    bad.__annotations__["return"] = fine.__annotations__["return"] = declared | None
    def third(n: int) -> bool:
        return n == 3

    arms = [step(allow_fallback(f), output="out") for f in (bad, fine)]
    pipe = flow(branch(third, *arms, modifies=["out"], name="b"), name="p")
    with pytest.raises(error, match=rf"^step 'p/b/bad' output 'out' is declared {said}"):
        pipe.compile(engine).run(pl.DataFrame({"n": [0, 1, 2, 3], "xs": [[1]] * 4}))
