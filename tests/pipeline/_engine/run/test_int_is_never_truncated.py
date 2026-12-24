"""A float where an `int` is declared must be whole: 7.0 is accepted, 7.5, NaN and inf are refused, in every mode."""
from decimal import Decimal
from typing import TypedDict

import polars as pl
import pytest

from decikit.pipeline.steps import allow_fallback, each, flow
from decikit.exceptions import DecikitError, NotIntegralError
from decikit.analytics.trees import TreeConfig
from decikit.types import Struct

NOT_WHOLE = [7.5, float("nan"), float("inf"), -float("inf")]
HALVES_TO_A_FRACTION = [15.0, float("nan"), float("inf"), -float("inf")]


def to_int(x: int) -> int:
    return x


def half(y: float) -> int:
    return y / 2


def maybe_half(y: float) -> int | None:
    return y / 2


def source(y: float) -> float:
    return y


def reader(source: int) -> bool:
    return source > 0


def band_points(band: str) -> int:
    return 1.5 if band == "a" else 2


@allow_fallback
def declared_python(y: float) -> int:
    return y


def test_a_not_integral_error_is_a_decikit_value_error():
    assert issubclass(NotIntegralError, (DecikitError, ValueError))


@pytest.mark.parametrize("value", NOT_WHOLE)
def test_a_record_input_declared_int_refuses_a_float_that_is_not_whole(bind, value):
    exe = bind(flow(to_int, name="p"))
    with pytest.raises(NotIntegralError, match="input 'x'"):
        exe.run({"x": value})


@pytest.mark.parametrize("value", NOT_WHOLE)
def test_a_frame_input_declared_int_refuses_a_float_that_is_not_whole(bind, value):
    exe = bind(flow(to_int, name="p"))
    with pytest.raises(NotIntegralError, match="input 'x'"):
        exe.run(pl.DataFrame({"x": [1.0, value]}))


@pytest.mark.parametrize("value", [Decimal("1.4"), Decimal("1.5"), Decimal("-2.5")])
def test_a_decimal_input_declared_int_refuses_a_fraction_as_a_record_and_a_frame(bind, value):
    exe = bind(flow(to_int, name="p"))
    with pytest.raises(NotIntegralError, match="input 'x'"):
        exe.run({"x": value})
    with pytest.raises(NotIntegralError, match="input 'x'"):
        exe.run(pl.DataFrame({"x": pl.Series([Decimal("1"), value], dtype=pl.Decimal(10, 2))}))


@pytest.mark.parametrize("copies", [1, 700], ids=["python-path", "vectorised-path"])
def test_a_decimal_item_field_declared_int_refuses_a_fraction_on_every_each_path(bind, copies):
    items = pl.Series([[{"x": Decimal("2")}, {"x": Decimal("1.50")}]] * copies,
                      dtype=pl.List(pl.Struct({"x": pl.Decimal(10, 2)})))
    exe = bind(flow(each("items", flow(to_int, name="item"), name="items"), name="p"))
    with pytest.raises(NotIntegralError, match="'x'.* got Decimal"):
        exe.run(pl.DataFrame({"items": items}))


def items_of(value, dtype, copies):
    # A null item beside it, so the column holds a null too.
    return pl.DataFrame({"items": [[{"x": value}, {"x": None}]] * copies},
                        schema={"items": pl.List(pl.Struct({"x": dtype}))})


def to_optional_int(x: int | None) -> int | None:
    return x


@pytest.mark.parametrize("copies", [2, 700], ids=["python-path", "vectorised-path"])
@pytest.mark.parametrize("value, dtype", [(2**63, pl.UInt64), (2.0**63, pl.Float64), (-1e19, pl.Float64), (1e19, pl.Float32),
                                          (Decimal(2**63), pl.Decimal(38, 0)), (2**63, pl.Int128)], ids=str)
def test_an_int_item_field_beyond_int64_is_refused_on_every_each_path(bind, copies, value, dtype):
    exe = bind(flow(each("items", flow(to_optional_int, name="item"), name="items"), name="p"))
    with pytest.raises(OverflowError):
        exe.run(items_of(value, dtype, copies))


@pytest.mark.parametrize("copies", [2, 700], ids=["python-path", "vectorised-path"])
@pytest.mark.parametrize("value, dtype", [(2**63 - 1, pl.UInt64), (2.0**63 - 1024, pl.Float64), (-2.0**63, pl.Float64),
                                          (Decimal(2**63 - 1), pl.Decimal(38, 0)), (-2**63, pl.Int128), (-4, pl.Int8)], ids=str)
def test_an_int_item_field_at_the_ends_of_int64_is_read_exactly_on_every_each_path(bind, copies, value, dtype):
    exe = bind(flow(each("items", flow(to_optional_int, name="item"), name="items"), name="p"))
    out = exe.run(items_of(value, dtype, copies))["items"].to_list()
    assert [[item["to_optional_int"] for item in row] for row in out] == [[int(value), None]] * copies


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "sNaN"])
def test_a_decimal_that_is_not_finite_for_an_int_record_input_is_refused(bind, value):
    exe = bind(flow(to_int, name="p"))
    with pytest.raises(NotIntegralError, match="input 'x'"):
        exe.run({"x": Decimal(value)})


def test_a_whole_decimal_is_accepted_for_an_int_input_as_a_record_and_a_frame(bind):
    exe = bind(flow(to_int, name="p"))
    assert exe.run({"x": Decimal("3.00")})["to_int"] == 3
    frame = pl.DataFrame({"x": pl.Series([Decimal("3.00"), Decimal("-4")], dtype=pl.Decimal(10, 2))})
    assert exe.run(frame)["to_int"].to_list() == [3, -4]


def test_a_whole_float_is_accepted_for_an_int_input_as_a_record_and_a_frame(bind):
    exe = bind(flow(to_int, name="p"))
    assert exe.run({"x": 7.0})["to_int"] == 7
    assert exe.run(pl.DataFrame({"x": [7.0, 8.0]}))["to_int"].to_list() == [7, 8]


@pytest.mark.parametrize("value", HALVES_TO_A_FRACTION)
def test_a_step_returning_a_float_that_is_not_whole_for_an_int_output_is_refused(bind, value):
    exe = bind(flow(half, name="p"))
    with pytest.raises(NotIntegralError, match="p/half"):
        exe.run({"y": value})
    with pytest.raises(NotIntegralError, match="p/half"):
        exe.run(pl.DataFrame({"y": [4.0, value]}))


def test_a_step_returning_a_whole_float_for_an_int_output_is_accepted(bind):
    exe = bind(flow(half, name="p"))
    assert exe.run({"y": 10.0})["half"] == 5
    assert exe.run(pl.DataFrame({"y": [4.0, 10.0]}))["half"].to_list() == [2, 5]


def test_an_optional_int_output_is_refused_too_and_a_null_is_not(bind):
    exe = bind(flow(maybe_half, name="p"))
    with pytest.raises(NotIntegralError, match="p/maybe_half"):
        exe.run({"y": 3.0})
    assert exe.run({"y": 4.0})["maybe_half"] == 2


def test_a_nan_from_a_float_step_into_an_int_output_is_refused_in_every_mode(bind):
    exe = bind(flow(source, half, name="p"))
    with pytest.raises(NotIntegralError):
        exe.run({"y": float("nan")})


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
def test_a_python_run_step_returning_a_float_that_is_not_whole_for_an_int_output_is_refused(bind):
    exe = bind(flow(band_points, name="p"))
    assert exe.run({"band": "b"})["band_points"] == 2
    with pytest.raises(NotIntegralError, match="p/band_points"):
        exe.run({"band": "a"})
    with pytest.raises(NotIntegralError, match="p/band_points"):
        exe.run(pl.DataFrame({"band": ["b", "a"]}))


def test_an_allow_fallback_step_returning_a_fraction_for_an_int_output_is_refused(bind):
    exe = bind(flow(declared_python, name="p"))
    assert exe.run({"y": 3.0})["declared_python"] == 3
    with pytest.raises(NotIntegralError, match="p/declared_python"):
        exe.run({"y": 3.5})


def test_a_tree_int_feature_refuses_a_fraction_in_a_record_and_a_frame(bind):
    tree = TreeConfig(name="t", feature_types={"n": "int"}, tree={
        "nodes": [{"id": "root", "data": {"type": "unary", "condition": {"op": "==", "feature": "n", "threshold": 7}}},
                  {"id": "yes", "data": {"type": "leaf", "result_idx": 1}},
                  {"id": "no", "data": {"type": "leaf", "result_idx": 0}}],
        "edges": [{"source": "root", "target": "yes", "data": {"sourceIndex": 0}},
                  {"source": "root", "target": "no", "data": {"sourceIndex": 1}}],
        "output": {"data": [{"hit": 0}, {"hit": 1}], "default": {"hit": -1}, "dtypes": [["hit", "Int64"]]}})
    exe = bind(tree)
    assert exe.run({"n": 7.0})["hit"] == 1
    with pytest.raises(NotIntegralError, match="input 'n'"):
        exe.run({"n": 7.5})
    with pytest.raises(NotIntegralError, match="input 'n'"):
        exe.run(pl.DataFrame({"n": [7.0, 7.5]}))


def test_an_int_input_next_to_a_float_step_is_read_unchanged(bind):
    exe = bind(flow(source, reader, name="p"))
    assert exe.run({"y": 0.5})["reader"] is True


class App(TypedDict):
    income: float
    dependants: int


def allowance(app: Struct[App]) -> int:
    return app["dependants"] * 10


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
@pytest.mark.parametrize("value", NOT_WHOLE)
def test_a_struct_int_field_refuses_a_float_that_is_not_whole_as_a_record_and_a_frame(engine, value):
    exe = flow(allowance, name="p").compile(engine)
    with pytest.raises(NotIntegralError, match="input 'app.dependants'"):
        exe.run({"app": {"income": 1.0, "dependants": value}})
    with pytest.raises(NotIntegralError, match="input 'app.dependants'"):
        exe.run(pl.DataFrame({"app": [{"income": 1.0, "dependants": 2.0}, {"income": 1.0, "dependants": value}]}))
    assert exe.run({"app": {"income": 1.0, "dependants": 2.0}})["allowance"] == 20
