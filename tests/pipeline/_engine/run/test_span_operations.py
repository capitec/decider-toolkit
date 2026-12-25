"""A `Text` value answers string operations, in every mode, exactly as CPython does."""
from contextlib import nullcontext

import polars as pl
import pytest
from numba.core import types
from numba.core.errors import TypingError

from decikit.exceptions import FallbackWarning, IRError
from decikit.pipeline._engine.run import Engine
from decikit.pipeline.steps import flow, helper, step
from decikit.pipeline._engine.params import input, missing_as, param
from decikit.types import Text
from decikit.types.text._operators import _span_eq
from decikit.types.text._numba import SPAN
from decikit.lab.testing import assert_equivalent

COMPILED = ("stepped", "fused")
# ASCII, empty, 2-byte, 3-byte, 4-byte and a null.
VALUES = ["private", "", "privé", "ééé", "café bar", "subénd",
          "\U0001f600x", None]
FRAME = pl.DataFrame({"sector": VALUES}, schema={"sector": pl.String})
WANT = "privé"


def eq_literal(sector: Text | None) -> bool:
    return sector == "privé"


def ne_literal(sector: Text | None) -> bool:
    return sector != "privé"


def eq_param(sector: Text | None, want: str = param("privé")) -> bool:
    return sector == want


def eq_global(sector: Text | None) -> bool:
    return sector == WANT


def code_points(sector: Text | None) -> int:
    return len(sector)


def starts(sector: Text | None) -> bool:
    return sector.startswith("priv")


def starts_param(sector: Text | None, prefix: str = param("priv")) -> bool:
    return sector.startswith(prefix)


def ends(sector: Text | None) -> bool:
    return sector.endswith("énd")


def starts_any(sector: Text | None) -> bool:
    return sector.startswith(("priv", "caf"))


def starts_any_param(sector: Text | None, prefix: str = param("priv")) -> bool:
    return sector.startswith((prefix, "caf"))


def ends_any(sector: Text | None) -> bool:
    return sector.endswith(("énd", "bar"))


def holds(sector: Text | None) -> bool:
    return "afé" in sector


def is_null(sector: Text | None) -> bool:
    return sector[1] < 0


def byte_length(sector: Text | None) -> int:
    return sector[1]


def filled(sector: Text = missing_as("unknown")) -> bool:
    return sector == "unknown"


STEPS = [eq_literal, ne_literal, eq_param, eq_global, code_points, starts, starts_param, ends,
         starts_any, starts_any_param, ends_any, holds, is_null, byte_length]

CPYTHON = {
    "eq_literal": [s == WANT for s in VALUES],
    "ne_literal": [s != WANT for s in VALUES],
    "eq_param": [s == WANT for s in VALUES],
    "eq_global": [s == WANT for s in VALUES],
    # A null has no CPython length; it reads as empty in every mode.
    "code_points": [0 if s is None else len(s) for s in VALUES],
    "starts": [s is not None and s.startswith("priv") for s in VALUES],
    "starts_param": [s is not None and s.startswith("priv") for s in VALUES],
    "ends": [s is not None and s.endswith("énd") for s in VALUES],
    "starts_any": [s is not None and s.startswith(("priv", "caf")) for s in VALUES],
    "starts_any_param": [s is not None and s.startswith(("priv", "caf")) for s in VALUES],
    "ends_any": [s is not None and s.endswith(("énd", "bar")) for s in VALUES],
    "holds": [s is not None and "afé" in s for s in VALUES],
    "is_null": [s is None for s in VALUES],
    "byte_length": [-1 if s is None else len(s.encode()) for s in VALUES],
}


@pytest.mark.parametrize("fn", STEPS)
@pytest.mark.parametrize("mode", COMPILED)
def test_span_operations_answer_as_cpython_does(mode, fn):
    exe = Engine.resolve(mode)(strict_compile=True).bind(flow(fn, name="p"))
    assert exe.run(FRAME)[fn.__name__].to_list() == CPYTHON[fn.__name__]
    assert exe.fallbacks() == {}


@pytest.mark.parametrize("fn", STEPS)
def test_every_mode_agrees_on_the_span_operations(fn):
    assert assert_equivalent(flow(fn, name="p"), FRAME)[fn.__name__].to_list() == CPYTHON[fn.__name__]


def test_a_missing_as_fill_reaches_a_span_step_in_every_mode():
    assert assert_equivalent(flow(filled, name="p"), FRAME)["filled"].to_list() == [False] * 7 + [True]


def test_a_prefix_that_is_not_a_string_is_refused_as_str_refuses_it():
    with pytest.raises(TypeError, match="startswith takes a str or a tuple of str, not int"):
        Text("private").startswith(("pub", 5))
    with pytest.raises(TypeError, match="endswith takes a str or a tuple of str, not NoneType"):
        Text("private").endswith(None)


def unrelated_pairs(low: int, high: int) -> int:
    # The span operations must not capture a plain pair of ints.
    same = (low, high) == (1, 2)
    return len((low, high)) + (10 if same else 0) + (100 if (low, high) < (1, 3) else 0)


@pytest.mark.parametrize("mode", COMPILED)
def test_a_plain_pair_of_ints_keeps_its_own_operations(mode):
    exe = Engine.resolve(mode)(strict_compile=True).bind(flow(unrelated_pairs, name="p"))
    out = exe.run(pl.DataFrame({"low": [1, 1], "high": [2, 9]}))
    assert out["unrelated_pairs"].to_list() == [112, 2]


def test_a_string_built_at_run_time_is_refused_not_answered_wrongly():
    # numba folds a str literal, even a sliced one; only a value it cannot see reaches this guard.
    with pytest.raises(TypingError, match="not against a string built at run time"):
        _span_eq(SPAN, types.unicode_type)


@pytest.mark.parametrize("mode", COMPILED)
def test_a_record_run_reads_one_record_through_the_same_operations(mode):
    exe = Engine.resolve(mode)(strict_compile=True).bind(flow(eq_literal, name="p"))
    assert exe.run({"sector": WANT})["eq_literal"] is True
    assert exe.run({"sector": "public"})["eq_literal"] is False


def other(sector: Text | None, alias: Text | None) -> bool:
    return sector == alias


def test_two_spans_compare_as_strings_in_every_mode():
    frame = pl.DataFrame({"sector": ["private", "public", None], "alias": ["private", WANT, None]})
    assert assert_equivalent(flow(other, name="p"), frame)["other"].to_list() == [True, False, False]


def undeclared_identity(value):
    return value


def compares_through_a_helper(sector: Text) -> bool:
    # No @helper, so the step runs in Python: it must still compare whole values.
    return undeclared_identity(sector) == "private"


def test_a_span_compares_the_same_way_when_the_step_runs_in_python():
    frame = pl.DataFrame({"sector": ["private", "public"]})
    with pytest.warns(FallbackWarning, match="p/compares_through_a_helper runs in Python, row by row"):
        out = assert_equivalent(flow(compares_through_a_helper, name="p"), frame)
    assert out["compares_through_a_helper"].to_list() == [True, False]


def echo(sector: Text | None) -> Text | None:
    return sector


@pytest.mark.parametrize("mode", COMPILED)
def test_a_text_output_is_copied_out_so_it_survives_the_frame_it_was_read_from(mode):
    import gc

    frame = pl.DataFrame({"sector": VALUES * 1000}, schema={"sector": pl.String})
    with (pytest.warns(FallbackWarning, match="p/echo runs in Python, row by row") if mode == "fused"
          else nullcontext()):
        out = Engine.resolve(mode)().bind(flow(echo, name="p")).run(frame)["echo"]
    del frame
    gc.collect()
    junk = [bytes(1_000_000) for _ in range(50)]  # churn the allocator over the freed frame
    assert out.to_list() == VALUES * 1000
    del junk


def null_first(sector: Text | None) -> int:
    if sector is None:
        return 100
    return 5 if sector.startswith("priv") else 20


def not_null_and(sector: Text | None) -> bool:
    return sector is not None and sector.startswith("priv")


def null_filled(sector: Text | None) -> bool:
    if sector is None:
        sector = "unknown"
    return sector == "unknown"


def blank_as_null(sector: Text | None) -> int:
    if sector == "":
        sector = None
    return 100 if sector is None else 20


def matched_null(sector: Text | None) -> str:
    match sector:
        case None:
            return "none"
        case _:
            return "some"


def null_in_a_closure(sector: Text | None) -> int:
    if sector is None:
        return 100
    return sum(1 for word in ("priv", "pub") if sector.startswith(word))


# A jump over a body this long needs more than one bytecode instruction.
_LONG = {}
exec("def long_body(sector, x):\n    if sector is None:\n" + "        x = x * 2.0 + 1.0\n" * 200 + "    return x\n", _LONG)
long_body = _LONG["long_body"]
long_body.__annotations__ = {"sector": Text | None, "x": float, "return": float}


@pytest.mark.parametrize("mode", ("interpreted", *COMPILED, "polars"))
@pytest.mark.parametrize("fn", [null_first, not_null_and, null_filled, blank_as_null, matched_null, null_in_a_closure,
                                long_body])
def test_a_null_text_tested_with_is_none_is_refused_when_the_pipeline_is_built(mode, fn):
    # It can never be true: the null is a `Text` too, so the null branch would silently never run.
    with pytest.raises(IRError, match=rf"p/{fn.__name__} tests 'sector is None'.*write `sector\[1\] < 0`"):
        flow(fn, name="p").compile(mode)


def null_code(sector: Text | None, score: float | None) -> int:
    if sector[1] < 0:
        return 100
    return 50 if score is None else 20


def test_the_null_test_the_error_names_answers_in_every_mode():
    frame = pl.DataFrame({"sector": ["private", "", None], "score": [None, 1.0, 1.0]})
    assert assert_equivalent(flow(null_code, name="p"), frame)["null_code"].to_list() == [50, 20, 100]


def never_null(sector: Text) -> int:
    return 100 if sector is None else 20


def never_null_filled(sector: Text | None = missing_as("unknown")) -> int:
    return 100 if sector is None else 20


def another_value(sector: Text | None) -> int:
    sector = sector or None
    return 100 if sector is None else 20


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("fn, want", [(never_null, [20, 20]), (never_null_filled, [20, 20]), (another_value, [20, 100])])
def test_is_none_is_allowed_where_no_null_text_reaches_it(fn, want):
    frame = pl.DataFrame({"sector": ["private", ""]})
    assert assert_equivalent(flow(fn, name="p"), frame)[fn.__name__].to_list() == want


def test_is_none_is_allowed_on_an_input_wired_with_a_fill():
    filled = step(null_first).with_defaults(sector=input("sector", missing="private"))
    assert assert_equivalent(flow(filled, name="p"), FRAME)["null_first"].to_list()[-1] == 5


def test_a_helper_that_tests_a_text_with_is_none_is_refused():
    with pytest.raises(IRError, match=r"helper 'missing' tests 'sector is None'.*write `sector\[1\] < 0`"):
        @helper(signatures=[((float, Text), bool)])
        def missing(cut, sector):
            return cut > 0 and sector is None
