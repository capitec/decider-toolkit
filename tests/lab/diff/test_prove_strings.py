"""`diff.prove` compares string constants as the characters written, escapes included."""
import pytest

from decikit.analytics.tables import DecisionTableConfig
from decikit.analytics.trees import TreeConfig
from decikit.lab import diff
from decikit.pipeline.steps import flow

pytest.importorskip("z3")

OUT = {"data": [{"o": 0}, {"o": 1}], "default": {"o": -1}, "dtypes": [["o", "Int64"]]}


def _tree(pattern):
    cond = {"op": "string_match", "feature": "s", "patterns": [pattern], "match_type": "exact"}
    doc = {"nodes": [{"id": "r", "data": {"type": "unary", "condition": cond}},
                     {"id": "a", "data": {"type": "leaf", "result_idx": 1}},
                     {"id": "b", "data": {"type": "leaf", "result_idx": 0}}],
           "edges": [{"source": "r", "target": "a", "data": {"sourceIndex": 0}},
                     {"source": "r", "target": "b", "data": {"sourceIndex": 1}}], "output": OUT}
    return flow(TreeConfig(name="t", tree=doc), name="term")


@pytest.mark.parametrize("pattern", ["\\u{41}", "\\u0041"])
def test_a_pattern_with_an_escape_is_compared_as_written(pattern):
    assert diff.prove(_tree(pattern), _tree("A")).identical is not True


def test_table_cells_with_an_escape_are_compared_as_written():
    def table(value):
        return flow(DecisionTableConfig.load({
            "type": "decision_table", "name": "t", "columns": {"c": "String", "o": "Int64"},
            "rows": [{"c": value, "o": 1}], "outputs": ["o"], "default": [0],
            "expression": {"type": "eq", "variable": "s", "value_column": "c"}}), name="term")

    assert diff.prove(table("caf\\u00e9"), table("café")).identical is not True
