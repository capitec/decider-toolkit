import pandas as pd
import polars as pl
import pytest

from decikit._utils.function_dispatch import decikit_function
from tests.testing import Parameters, TestCase

pytest_plugins = ["pytester"]

TEST_MODULE = '''
import polars as pl

from tests.testing import Parameters, TestCase


def calculate(a, b):
    return a + b


test = TestCase(calculate)
test.add_test(name="addition", description="Test addition", parameters=Parameters(5, 5), expected=10)
test.add_test(name="multiplication", description="Test multiplication", parameters=Parameters(5, 5), expected=25)

frames = TestCase(lambda df: df.with_columns(pl.col("x") * 2))
frames.add_test(name="doubles", parameters=Parameters(pl.DataFrame({"x": [1, 2]})),
                expected=pl.DataFrame({"x": [2, 4]}))
'''


@pytest.fixture
def run(pytester):
    pytester.makepyfile(test_calc=TEST_MODULE)
    return lambda *args: pytester.runpytest("-p", "tests.testing.plugin", *args)


def test_each_registered_test_is_its_own_pytest_test(run):
    result = run("-v")
    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines([
        "*test_calc.py::test?addition? PASSED*",
        "*test_calc.py::test?multiplication? FAILED*",
        "*test_calc.py::frames?doubles? PASSED*",
    ])


def test_a_failure_shows_the_call_and_both_values(run):
    run().stdout.fnmatch_lines(["*AssertionError: calculate(5, 5) returned 10, expected 25*"])


def test_registered_tests_select_by_name(run):
    run("-k", "addition").assert_outcomes(passed=1, deselected=2)


def test_the_description_is_recorded(run, pytester):
    run("--junitxml=report.xml")
    assert 'name="description" value="Test addition"' in (pytester.path / "report.xml").read_text()


def test_names_are_unique():
    test = TestCase(abs)
    test.add_test(name="positive", parameters=Parameters(1), expected=1)
    with pytest.raises(ValueError, match="already has a test named 'positive'"):
        test.add_test(name="positive", parameters=Parameters(2), expected=2)


@pytest.mark.parametrize(("result", "expected"), [
    (pl.DataFrame({"x": [1]}), pl.DataFrame({"x": [1.0]})),            # dtypes ignored
    (pl.DataFrame({"x": [1]}).lazy(), pl.DataFrame({"x": [1]})),
    (pl.Series("x", [0.1 + 0.2]), pl.Series("x", [0.3])),              # approximate
    (pd.Series([1, 2], name="x"), pl.Series("x", [1, 2])),             # pandas as polars
    (float("nan"), float("nan")),
    ({"a": 1}, {"a": 1}),
])
def test_results_compare_by_kind(result, expected):
    test = TestCase(lambda: result)
    test.run_test(test.add_test(name="same", expected=expected))


def test_a_different_frame_fails():
    test = TestCase(lambda: pl.DataFrame({"x": [1]}))
    with pytest.raises(AssertionError):
        test.run_test(test.add_test(name="differs", expected=pl.DataFrame({"x": [2]})))


DISPATCHED_MODULE = '''
import pandas as pd
import polars as pl

from decikit._utils.function_dispatch import decikit_function
from tests.testing import Parameters, TestCase


@decikit_function
def double(value: float | None, by: int = 2) -> float | None:
    return None if value is None else value * by


@decikit_function
def double(value: pl.Expr, by: int = 2) -> pl.Expr:
    return value * by


@decikit_function
def double(value: pl.Series, by: int = 2) -> pl.Series:
    return value * by


@decikit_function
def double(value: pd.Series, by: int = 2) -> pd.Series:
    return value * by + (1 if WRONG_PANDAS else 0)


WRONG_PANDAS = {wrong}

test = TestCase(double)
test.add_test(name="rows", parameters=Parameters(value={{"v": [1.0, 2.5, None]}}, by=3),
              expected={{"v": [3.0, 7.5, None]}})
'''


@pytest.mark.parametrize("wrong", [False, True])
def test_a_dict_runs_every_signature_as_a_subtest(pytester, wrong):
    pytester.makepyfile(test_double=DISPATCHED_MODULE.format(wrong=wrong))
    result = pytester.runpytest("-p", "tests.testing.plugin", "-v")
    result.stdout.fnmatch_lines([
        "*test?rows? SUBPASSED?native: value: float | None?*",
        "*test?rows? SUBPASSED?polars_lazy: value: Expr?*",
        "*test?rows? SUBPASSED?polars: value: Series?*",
        f"*test?rows? SUB{'FAILED' if wrong else 'PASSED'}?pandas: value: Series?*",
    ])
    if wrong:
        result.stdout.fnmatch_lines(["*double [[]pandas: value: Series[]]: 2 of 3 rows differ*",
                                     "*row 0: got 4.0, expected 3.0*"])


def test_each_overload_is_read_from_its_annotations():
    def plain(x: int, y: str = "a") -> int:
        return x

    def frame(x: pl.DataFrame) -> pl.DataFrame:
        return x

    assert [o.label for o in TestCase(plain).overloads(Parameters(x={"x": [1]}))] == ["native: x: int"]
    assert [o.kind for o in TestCase(plain).overloads(Parameters({"x": [1]}, "b"))] == ["native"]   # positional too
    test = TestCase(frame)
    with pytest.raises(TypeError, match="no overload taking"):
        test.run_test(test.add_test(name="frame", parameters=Parameters(x={"x": [1]}), expected={"x": [1]}))


SAME_KIND_MODULE = '''
import polars as pl

from decikit._utils.function_dispatch import decikit_function
from tests.testing import Parameters, TestCase


@decikit_function
def half(value: int) -> float:
    return value / 2


@decikit_function
def half(value: float) -> float:
    return value / 2 + 1      # wrong: only this overload


@decikit_function
def half(value: pl.DataFrame) -> pl.DataFrame:
    return value


test = TestCase(half)
test.add_test(name="rows", parameters=Parameters(value={{"v": [2, 4]}}), expected={{"v": [1.0, 2.0]}})
'''


def test_overloads_of_one_kind_are_separate_subtests(pytester):
    pytester.makepyfile(test_half=SAME_KIND_MODULE.format())
    result = pytester.runpytest("-p", "tests.testing.plugin", "-v", "-rs")
    result.stdout.fnmatch_lines([
        "*test?rows? SUBPASSED?native: value: int?*",
        "*test?rows? SUBFAILED?native: value: float?*",
        "*test?rows? SUBSKIPPED?skipped: value: DataFrame?*",
    ])


def test_a_dict_needs_one_value_per_expected_row():
    test = TestCase(lambda x: x)
    case = test.add_test(name="short", parameters=Parameters(x={"x": [1, 2]}), expected={"x": [1]})
    with pytest.raises(ValueError, match="one value per expected row"):
        test.run_test(case)


def test_a_signature_must_keep_the_name():
    @decikit_function
    def renamed(value: pl.Series) -> pl.Series:
        return value.alias("other")

    test = TestCase(renamed)
    case = test.add_test(name="name", parameters=Parameters(value={"v": [1]}), expected={"v": [1]})
    with pytest.raises(AssertionError, match="named its result 'other', expected 'v'"):
        test.run_test(case)


def test_a_real_dict_argument_is_not_a_column():
    test = TestCase(lambda mapping: mapping["a"])
    test.run_test(test.add_test(name="dict", parameters=Parameters({"a": 1}), expected=1))
