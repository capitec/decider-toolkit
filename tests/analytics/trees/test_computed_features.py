"""Computed features: an expression over columns, evaluated as data by the compiled walker."""
import polars as pl
import pytest

from decikit.pipeline import _engine as engine
from decikit.pipeline._engine import Engine, FusedEngine
from decikit.pipeline._engine.compile import kernel
from decikit.pipeline.steps.expr import parse
from decikit.analytics.trees import TreeConfig, _walker as walker

FRAME = pl.DataFrame({"x": [25.0, 15.0], "y": [10.0, 10.0]})


def two_leaf(condition: dict, name: str = "risk") -> TreeConfig:
    return TreeConfig(name=name, tree={
        "nodes": [{"id": "root", "data": {"type": "unary", "condition": condition}},
                  {"id": "hi", "data": {"type": "leaf", "result_idx": 0}},
                  {"id": "lo", "data": {"type": "leaf", "result_idx": 1}}],
        "edges": [{"source": "root", "target": "hi", "data": {"sourceIndex": 0}},
                  {"source": "root", "target": "lo", "data": {"sourceIndex": 1}}],
        "output": {"data": [{"r": 1.0}, {"r": 0.0}], "default": {"r": -1.0}, "dtypes": [["r", "Float64"]]},
    })


def computed(expression: str) -> dict:
    return {"type": "computed", "expression": expression}


def test_a_tree_with_a_computed_feature_round_trips_through_json():
    tree = two_leaf({"op": ">", "feature": computed("x - y"), "threshold": 10.0})
    assert TreeConfig.load(tree.model_dump_json()) == tree


def test_a_computed_feature_used_as_a_tree_condition(run):
    tree = two_leaf({"op": ">", "feature": computed("x - y"), "threshold": 10.0})
    # 25 - 10 = 15 > 10: hi; 15 - 10 = 5: lo.
    assert run(tree, FRAME)["r"].to_list() == [1.0, 0.0]


def test_a_whole_condition_as_one_computed_boolean(run):
    tree = two_leaf({"op": "is_true", "feature": computed("x - y > 10")})
    assert run(tree, FRAME)["r"].to_list() == [1.0, 0.0]


def test_a_computed_features_columns_are_the_tree_inputs():
    tree = two_leaf({"op": ">", "feature": computed("x - y"), "threshold": 10.0})
    assert sorted(i.name for i in engine.to_ir(tree).inputs) == ["x", "y"]


@pytest.mark.parametrize("expression, x, y", [
    ("min(x, y, 3) + max(x, y) * 2", 4.0, 7.0),
    ("abs(x - y) ** 2 // 3 % 5", 4.0, 7.5),
    ("-(x / y) + (not x > y) - (x > 1 and y < 1) + (x < 1 or y > 1)", 2.0, 8.0),
    ("(x != y) + (x == y) * 10 + (x <= y) * 100 + (x >= y) * 1000", 3.0, 3.0),
])
def test_every_operator_agrees_between_the_walkers(run, expression, x, y):
    expected = parse(expression).evaluate({"x": x, "y": y})
    tree = two_leaf({"op": "==", "feature": computed(expression), "threshold": float(expected)})
    assert run(tree, pl.DataFrame({"x": [x], "y": [y]}))["r"].to_list() == [1.0]


@pytest.mark.parametrize("expression, op, threshold", [
    ("max(y, x)", ">", 0.5), ("min(y, x)", ">", 0.5), ("(y > 0) + (x > 0)", ">", 0.0),
    ("y or x", "==", 1.0), ("y and x", "==", 1.0), ("not x", "==", 0.0), ("y ** x", "==", 1.0), ("x ** 0", "==", 1.0),
    # Division by zero, before the null in reading order.
    ("y / (y - 1) - x", "<", 9.0), ("y // (y - 1) - x", "<", 9.0), ("y % (y - 1) - x", "<", 9.0),
])
def test_a_computed_feature_over_a_null_is_unknown_in_every_mode(run, expression, op, threshold):
    tree = two_leaf({"op": op, "feature": computed(expression), "threshold": threshold})
    frame = pl.DataFrame({"x": [None], "y": [1.0]}, schema={"x": pl.Float64, "y": pl.Float64})
    assert run(tree, frame)["r"].to_list() == [0.0]
    for mode in ("interpreted", "stepped", "fused", "polars"):
        assert Engine.resolve(mode)().bind(tree).run({"x": None, "y": 1.0})["r"] == 0.0, mode


@pytest.mark.parametrize("mode", ["interpreted", "stepped", "fused", "polars"])
def test_a_division_by_zero_with_no_null_input_raises(mode):
    tree = two_leaf({"op": ">", "feature": computed("x / y"), "threshold": 0.0})
    with pytest.raises(ZeroDivisionError):
        Engine.resolve(mode)().bind(tree).run(pl.DataFrame({"x": [1.0], "y": [0.0]}))


def test_editing_a_literal_inside_an_expression_never_recompiles():
    frame = pl.DataFrame({"x": [4.0]})
    FusedEngine().bind(two_leaf({"op": ">", "feature": computed("x * 2"), "threshold": 10.0})).run(frame)
    before = len(walker.walk.signatures), len(kernel._KERNELS)
    answers = [FusedEngine().bind(two_leaf({"op": ">", "feature": computed(f"x * {k}"), "threshold": 10.0})).run(frame)["r"].to_list() for k in (2.0, 100.0, 0.1, 3, 4, 5, 6, 7)]
    assert (len(walker.walk.signatures), len(kernel._KERNELS)) == before
    assert answers[0] != answers[1]


def test_a_power_with_no_real_result_is_unknown_and_an_overflow_is_infinite_in_every_mode(run):
    tree = two_leaf({"op": ">", "feature": computed("a ** b"), "threshold": 0.0})
    frame = pl.DataFrame({"a": [-8.0, 80.0, -80.0, 0.0, -80.0], "b": [1 / 3, 400.0, 401.0, -1.0, 400.5]})
    assert run(tree, frame)["r"].to_list() == [0.0, 1.0, 0.0, 1.0, 0.0]
