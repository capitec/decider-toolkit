"""One param name written in several nodes of a tree: one param when the refs agree, else an error at build."""
from __future__ import annotations

import polars as pl
import pytest

from decikit.analytics.trees import TreeConfig
from decikit.pipeline._engine import to_ir

CUT = {"param": "cut", "default": 30}
# "A" above the first cut on x, else "B" above the second cut on y, else "D".
DF = pl.DataFrame({"x": [40.0, 0.0, 0.0], "y": [0.0, 40.0, 0.0]})


def tree(first, second, **doc):
    def test(feature, threshold, idx, **other):
        return {"type": "unary", "condition": {"op": ">", "feature": feature, "threshold": threshold},
                "then": {"type": "leaf", "result_idx": idx}, **other}

    return TreeConfig.load({"type": "tree", "name": "t", "tree": {
        "type": "flat_rule", "rule": {"rule": test("x", first, 0, otherwise=test("y", second, 1))},
        "output": {"data": [{"band": "A"}, {"band": "B"}], "default": {"band": "D"}, "dtypes": [["band", "String"]]},
        **doc}})


def test_refs_that_agree_are_one_param(run):
    assert run(tree(CUT, CUT), DF)["band"].to_list() == ["A", "B", "D"]
    assert run(tree(CUT, CUT), DF, {"t": {"cut": 50.0}})["band"].to_list() == ["D", "D", "D"]
    shared = {"param": "cut", "shared": True}
    assert run(tree(shared, shared), DF, {"shared": {"cut": 30.0}})["band"].to_list() == ["A", "B", "D"]


@pytest.mark.parametrize("first, second", [(CUT, {"param": "cut"}), ({"param": "cut"}, CUT)])
def test_a_default_given_by_one_ref_is_the_params_default(run, first, second):
    assert tree(first, second).parameters() == {"t": {"cut": {"type": "float", "default": 30}}}
    assert run(tree(first, second), DF)["band"].to_list() == ["A", "B", "D"]


@pytest.mark.parametrize("first, second", [(30, 50), (50, 30)])
def test_two_defaults_for_one_param_are_refused(first, second):
    # Which node is encoded first is not the document's order, so neither default may win silently.
    with pytest.raises(ValueError, match="tree node .*: param 'cut' has two defaults"):
        to_ir(tree({"param": "cut", "default": first}, {"param": "cut", "default": second}))


@pytest.mark.parametrize("shared_first", [True, False])
def test_a_local_and_a_shared_param_of_one_name_are_refused(shared_first):
    refs = [{**CUT, "shared": True}, CUT]
    with pytest.raises(ValueError, match="tree node .*: param 'cut' is read from .*shared.cut.*rename one"):
        to_ir(tree(*refs) if shared_first else tree(*reversed(refs)))


def test_the_parameters_block_and_a_ref_must_give_the_same_default(run):
    def block(default):
        return {"parameters": {"cut": {"type": "Float64", "default_value": default}}}

    assert run(tree(CUT, {"param": "cut"}, **block(30)), DF)["band"].to_list() == ["A", "B", "D"]
    with pytest.raises(ValueError, match="param 'cut' has two defaults"):
        to_ir(tree(CUT, {"param": "cut"}, **block(50)))
