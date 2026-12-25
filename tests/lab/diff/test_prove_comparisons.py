"""`diff.prove` on trees whose computed features compare two columns, as `expr_condition` builds them."""
import pytest

from decikit.analytics.trees import TreeConfig, expr_condition
from decikit.lab import diff
from decikit.pipeline.steps import flow

pytest.importorskip("z3")

OUT = {"data": [{"o": 0}, {"o": 1}], "default": {"o": -1}, "dtypes": [["o", "Int64"]]}


def _prove(old, new):
    return diff.prove(flow(expr_condition(old, name="ok"), name="term"), flow(expr_condition(new, name="ok"), name="term"))


def _tree(expression, then, otherwise):
    cond = {"op": "is_true", "feature": {"type": "computed", "expression": expression}}
    doc = {"nodes": [{"id": "r", "data": {"type": "unary", "condition": cond}},
                     {"id": "a", "data": {"type": "leaf", "result_idx": then}},
                     {"id": "b", "data": {"type": "leaf", "result_idx": otherwise}}],
           "edges": [{"source": "r", "target": "a", "data": {"sourceIndex": 0}},
                     {"source": "r", "target": "b", "data": {"sourceIndex": 1}}], "output": OUT}
    return flow(TreeConfig(name="t", tree=doc), name="term")


@pytest.mark.parametrize("old, new", [("not (a < b)", "a >= b"), ("a > b and c > 1", "c > 1 and a > b")])
def test_two_ways_to_write_a_two_column_condition_are_proved_identical(old, new):
    proof = _prove(old, new)
    assert (proof.tier, proof.identical) == ("smt", True), proof.reason


def test_conditions_that_differ_where_the_columns_are_equal_are_not_proved_identical():
    assert _prove("a > b", "a >= b").identical is not True


@pytest.mark.parametrize("op, opposite", [("<", ">="), (">", "<="), ("==", "!=")])
def test_a_comparison_and_its_opposite_differ_only_on_a_null(op, opposite):
    # A null makes both comparisons unknown, so each tree takes its otherwise branch: 0 in one, 1 in the other.
    proof = diff.prove(_tree(f"a {op} b", 1, 0), _tree(f"a {opposite} b", 0, 1))
    assert proof.tier == "smt" and proof.identical is None, proof.reason
    assert None in proof.evidence.counterexample.values()
