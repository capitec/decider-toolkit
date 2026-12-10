"""`diff.prove` does not certify trees whose route-derived columns differ."""
import pytest

from decikit.analytics.trees import TreeConfig
from decikit.lab import diff
from decikit.pipeline.steps import flow

pytest.importorskip("z3")

OUT = {"data": [{"o": 0}, {"o": 1}], "default": {"o": -1}, "dtypes": [["o", "Int64"]]}


def _tree(path_columns=None):
    cond = {"op": ">", "feature": "x", "threshold": 5}
    doc = {"nodes": [{"id": "r", "data": {"type": "unary", "condition": cond}},
                     {"id": "a", "data": {"type": "leaf", "result_idx": 1}},
                     {"id": "b", "data": {"type": "leaf", "result_idx": 0}}],
           "edges": [{"source": "r", "target": "a", "data": {"sourceIndex": 0}},
                     {"source": "r", "target": "b", "data": {"sourceIndex": 1}}], "output": OUT}
    return flow(TreeConfig(name="t", tree=doc, path_columns=path_columns), name="term")


def _reason(tag):
    return lambda route, tree: {"reason": tag}


@pytest.mark.parametrize("old, new", [(_reason("v1"), _reason("v2")), (None, _reason("v1"))])
def test_trees_with_different_path_columns_are_not_proved_identical(old, new):
    assert diff.prove(_tree(path_columns=old), _tree(path_columns=new)).identical is not True
