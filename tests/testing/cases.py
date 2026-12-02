from __future__ import annotations

import inspect
import math
import types
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal, Union, get_args, get_origin

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from decikit._utils.function_dispatch import Dispatcher, _matches

Kind = Literal["native", "polars", "polars_lazy", "pandas"]

# The kind of input each annotation takes; a union takes the kind of its first non-None member.
_KINDS: dict[type, Kind] = {pl.Series: "polars", pl.Expr: "polars_lazy", pd.Series: "pandas"}
_NATIVE = (int, float, bool, str)


class Parameters:
    """The arguments one registered test calls its function with.

    An argument written `{name: [values]}` is a column: the test then runs
    every signature of the function, each taking the column in its own form
    (see `TestCase`).

    Example::

        Parameters(5, 5)                                         # calculate(5, 5)
        Parameters(probability_default={"pd": [0.1, 0.2]})       # a column "pd", every signature of credit_score
    """

    __slots__ = ("args", "kwargs")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs

    def __repr__(self) -> str:
        return f"Parameters({self.signature()})"

    def signature(self) -> str:
        """The arguments as written in a call: `"5, 5"`, `"0.04, base_score=600"`."""
        return ", ".join([repr(a) for a in self.args] + [f"{k}={v!r}" for k, v in self.kwargs.items()])


@dataclass(frozen=True, slots=True)
class Column:
    """A column argument or expected result: `{name: [values]}`."""

    name: str | None
    values: list


@dataclass(frozen=True, slots=True)
class Case:
    """One registered test of a `TestCase`."""

    name: str
    description: str
    parameters: Parameters
    expected: Any


class TestCase:
    """Tests of one function, each a call and its expected result; pytest runs each as its own test.

    Assign it to any module-level name in a test module: the plugin in
    `tests/testing/plugin.py` collects every registered test as
    `<variable>[<name>]`, so `-k`, `-v` and the failure report treat it like
    any other test. The `description` is recorded in the report's
    `user_properties` (e.g. JUnit XML).

    Without a column argument the test is one call. Polars frames and series
    compare with `assert_frame_equal` / `assert_series_equal`, approximately
    and ignoring dtypes; pandas ones are converted to polars first. Anything
    else compares with `==`, NaN equal to NaN.

    With a column argument, `{name: [values]}`, every overload of the
    function (one, for a plain function) runs as its own subtest, calling that
    overload directly; its kind is read from the annotation of the column's
    parameter:

    - pandas (`pd.Series`): the column as `pd.Series(values, name=name)`;
    - polars (`pl.Series`): as `pl.Series(name, values)`;
    - polars_lazy (`pl.Expr`): as `pl.col(name)`, run in a lazy frame of the
      columns and then collected;
    - native (`int`, `float`, `bool`, `str`, optional or not): one call per
      row, compared one by one.

    An overload the arguments don't fit, of a type with no conversion
    (`pl.DataFrame`), or native with a row its annotation doesn't take (an
    `int` overload and a `None` row: the dispatcher never sends it there; an
    int row does fit a `float`), is a skipped subtest. Other arguments are passed as
    given to every call. `expected` is
    `{name: [values]}` (or a list, or a series): one value per row; numbers
    compare approximately and `None` equals NaN (both missing). Every kind but
    native must also keep `name`.

    Example::

        from tests.testing import Parameters, TestCase

        test = TestCase(calculate)
        test.add_test(name="addition", description="Test addition", parameters=Parameters(5, 5), expected=10)
        # pytest: test_calc.py::test[addition] PASSED

        scores = TestCase(credit_score)
        scores.add_test(name="defaults", parameters=Parameters(probability_default={"pd": [0.1, None]}),
                        expected={"pd": [645, None]})
        # pytest: scores[defaults] SUBPASSED[native: probability_default: float | None]
        #         scores[defaults] SUBPASSED[polars_lazy: probability_default: Expr]  ... one per overload
    """

    # Not a test class itself: pytest would otherwise try to collect `TestCase` wherever it is imported.
    __test__ = False

    def __init__(self, function: Dispatcher | Callable[..., Any]) -> None:
        self.function = function
        self.cases: list[Case] = []

    def add_test(self, name: str, description: str = "", parameters: Parameters | None = None,
                 expected: Any = None) -> Case:
        """Register a test: the function called with `parameters` must give `expected`.

        Example::

            test.add_test(name="multiplication", parameters=Parameters(5, 5), expected=25)
            scores.add_test(name="rows", parameters=Parameters(probability_default={"pd": [0.1, 0.2]}),
                            expected={"pd": [645, 622]})
        """
        if any(c.name == name for c in self.cases):
            raise ValueError(f"{self._label()} already has a test named {name!r}; test names are their pytest ids")
        case = Case(name, description, Parameters() if parameters is None else parameters, expected)
        self.cases.append(case)
        return case

    def run_test(self, case: Case, subtests: pytest.Subtests | None = None) -> None:
        """Run one registered test: one call, or one subtest per overload when it has a column argument.

        Without `subtests` (pytest's fixture) the overloads run one after another, the first failure raising.
        """
        args, kwargs = case.parameters.args, case.parameters.kwargs
        if not any(_column(v) for v in (*args, *kwargs.values())):
            result = self.function(*args, **kwargs)
            _assert_same(result, case.expected, f"{self._label()}({case.parameters.signature()})"[:200])
            return
        expected = _expected(case.expected)
        columns = [c for c in map(_column, (*args, *kwargs.values())) if c]
        lengths = {c.name: len(c.values) for c in columns}
        if any(n != len(expected.values) for n in lengths.values()):
            raise ValueError(f"{case.name}: every column needs one value per expected row "
                             f"({len(expected.values)}); got {lengths}")
        overloads = self.overloads(case.parameters)
        if all(o.kind is None for o in overloads):
            raise TypeError(f"{self._label()} has no overload taking the column arguments of "
                            f"{case.parameters!r} as native values, pl.Series, pl.Expr or pd.Series")
        for overload in overloads:
            with nullcontext() if subtests is None else subtests.test(msg=overload.label):
                if overload.kind is None:
                    if subtests is None:
                        continue
                    pytest.skip(overload.reason)
                got = _call(overload.function, overload.kind, case.parameters, len(expected.values))
                _assert_rows(got, expected, overload.kind, f"{self._label()} [{overload.label}]")

    def overloads(self, parameters: Parameters) -> list[Overload]:
        """Every overload of the function (the function itself, if not a `decikit_function`), in definition order.

        Example::

            [o.label for o in TestCase(credit_score).overloads(Parameters(probability_default={"pd": [0.1]}))]
            # ["native: probability_default: float | None", "polars_lazy: probability_default: Expr", ...]
        """
        functions = self.function.overloads if isinstance(self.function, Dispatcher) else (self.function,)
        return [_overload(f, parameters) for f in functions]

    def _label(self) -> str:
        return getattr(self.function, "__qualname__", None) or repr(self.function)


@dataclass(frozen=True, slots=True)
class Overload:
    """One overload, as a test with column arguments runs it: its kind, or why it can't run (`kind` `None`)."""

    function: Callable[..., Any]
    kind: Kind | None
    label: str
    reason: str = ""


def _call(function: Callable[..., Any], kind: Kind, parameters: Parameters, rows: int) -> Any:
    if kind == "native":
        return [function(*_each(parameters.args, lambda c: c.values[i]),
                         **_each(parameters.kwargs, lambda c: c.values[i])) for i in range(rows)]
    if kind == "polars":
        def as_input(c: Column) -> Any:
            return pl.Series(c.name, c.values)
    elif kind == "pandas":
        def as_input(c: Column) -> Any:
            return pd.Series(c.values, name=c.name)
    else:
        def as_input(c: Column) -> Any:
            return pl.col(c.name)
    result = function(*_each(parameters.args, as_input), **_each(parameters.kwargs, as_input))
    if kind != "polars_lazy":
        return result
    # Built as an expression, run in a lazy frame of the columns, then collected.
    columns = [c for c in map(_column, (*parameters.args, *parameters.kwargs.values())) if c]
    return pl.DataFrame({c.name: c.values for c in columns}).lazy().select(result).collect().to_series(0)


def _column(value: Any) -> Column | None:
    """`{name: [values]}` as a `Column`; anything else (a real dict argument included) is not one."""
    if isinstance(value, Mapping) and len(value) == 1:
        ((name, values),) = value.items()
        if isinstance(name, str) and isinstance(values, (list, tuple)):
            return Column(name, list(values))
    return None


def _each(arguments: Any, convert: Callable[[Column], Any]) -> Any:
    """`arguments` (a tuple or a dict) with every column converted."""
    if isinstance(arguments, Mapping):
        return {k: convert(c) if (c := _column(v)) else v for k, v in arguments.items()}
    return tuple(convert(c) if (c := _column(v)) else v for v in arguments)


def _expected(value: Any) -> Column:
    if (column := _column(value)) is not None:
        return column
    if isinstance(value, pl.Series):
        return Column(value.name, value.to_list())
    if isinstance(value, pd.Series):
        return Column(value.name, value.tolist())
    return Column(None, list(value))


def _overload(function: Callable[..., Any], parameters: Parameters) -> Overload:
    """`function` with the one kind every column's parameter takes, or why there is none."""
    signature = inspect.signature(function, eval_str=True)
    try:
        bound = signature.bind(*parameters.args, **parameters.kwargs)
    except TypeError as error:
        return Overload(function, None, f"skipped: {signature}", f"the arguments don't fit {signature}: {error}")
    names = [name for name, v in bound.arguments.items() if _column(v)]
    annotations = ", ".join(f"{n}: {_annotation(signature.parameters[n].annotation)}" for n in names)
    kinds = {_kind(signature.parameters[n].annotation) for n in names}
    if len(kinds) != 1 or None in kinds:
        return Overload(function, None, f"skipped: {annotations}",
                        f"no single kind (native, pl.Series, pl.Expr, pd.Series) for {annotations}")
    kind = kinds.pop()
    label = f"{kind}: {annotations}"
    if kind == "native":
        # Called directly, an overload only gets the rows the dispatcher would send it.
        for name in names:
            annotation, column = signature.parameters[name].annotation, _column(bound.arguments[name])
            wrong = [v for v in column.values if not _takes(annotation, v)]
            if wrong:
                return Overload(function, None, label, f"{wrong[0]!r} in column {column.name!r} is not "
                                                       f"{_annotation(annotation)}; the dispatcher never sends it here")
    return Overload(function, kind, label)


def _takes(annotation: Any, value: Any) -> bool:
    """Whether a native overload takes `value`: as the dispatcher matches it, an int also where a float is (PEP 484)."""
    return _matches(value, annotation) or (type(value) is int and _matches(float(value), annotation))


def _annotation(annotation: Any) -> str:
    return annotation.__name__ if isinstance(annotation, type) else str(annotation).replace("typing.", "")


def _kind(annotation: Any) -> Kind | None:
    members = get_args(annotation) if get_origin(annotation) in (Union, types.UnionType) else (annotation,)
    for member in members:
        if member is type(None):
            continue
        member = get_origin(member) or member
        if member in _KINDS:
            return _KINDS[member]
        return "native" if member in _NATIVE else None
    return None


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _same_value(got: Any, expected: Any) -> bool:
    if _missing(got) or _missing(expected):
        return _missing(got) and _missing(expected)
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)) and not isinstance(got, bool):
        # The tolerance assert_series_equal uses.
        return math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-8)
    return got == expected


def _assert_rows(got: Any, expected: Column, kind: Kind, label: str) -> None:
    if kind != "native" and expected.name is not None and getattr(got, "name", None) != expected.name:
        raise AssertionError(f"{label} named its result {getattr(got, 'name', None)!r}, expected {expected.name!r}")
    values = _expected(got).values
    if len(values) != len(expected.values):
        raise AssertionError(f"{label} returned {len(values)} rows, expected {len(expected.values)}")
    wrong = [f"row {i}: got {g!r}, expected {e!r}" for i, (g, e) in enumerate(zip(values, expected.values))
             if not _same_value(g, e)]
    if wrong:
        raise AssertionError(f"{label}: {len(wrong)} of {len(values)} rows differ\n  " + "\n  ".join(wrong[:10]))


def _assert_same(result: Any, expected: Any, call: str) -> None:
    result, expected = _as_polars(result), _as_polars(expected)
    if isinstance(result, pl.DataFrame) or isinstance(expected, pl.DataFrame):
        assert_frame_equal(result, expected, check_exact=False, check_dtypes=False)
    elif isinstance(result, pl.Series) or isinstance(expected, pl.Series):
        assert_series_equal(result, expected, check_exact=False, check_dtypes=False)
    elif not (_missing(result) and _missing(expected)) and not (result == expected):
        raise AssertionError(f"{call} returned {result!r}, expected {expected!r}")


def _as_polars(value: Any) -> Any:
    if isinstance(value, pl.LazyFrame):
        return value.collect()
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return pl.from_pandas(value)
    return value
