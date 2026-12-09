import json

import pytest

from decikit._tooling.mcp import _trees as T


@pytest.fixture
def tree(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"type": "tree", "name": "t", "tree": {"nodes": [], "edges": [], "output": {
        "data": [{"band": "A"}], "default": {"band": "D"}, "dtypes": [["band", "String"]]}}}))
    T.tree_add_node(str(path), None, 0, {"type": "unary", "condition": {"op": ">", "feature": "score", "threshold": 600}})
    return path


@pytest.mark.parametrize("data", [{"type": "unary"}, {"type": "composite"}, {"type": "cases", "conditions": []},
                                  {"type": "unary", "condition": {"op": ">"}}])
def test_incomplete_node_data_is_refused_with_problems(tree, data):
    before = tree.read_text()
    reply = T.tree_add_node(str(tree), "score_gt", 0, data)
    assert reply["saved"] is False and reply["problems"]
    assert tree.read_text() == before
