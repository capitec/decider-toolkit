"""What a stored tree document may hold beside the tree, and what is refused by name."""
import polars as pl
import pydantic
import pytest

from decikit.analytics.trees import TreeConfig
from decikit.pipeline._engine import Engine

LEAF = {"type": "leaf", "result_idx": 0}
OUTPUT = {"data": [{"b": "A"}], "default": {"b": "D"}, "dtypes": [["b", "String"]]}
OVER = {"op": ">", "feature": "x", "threshold": 0}


def _tree(rule, output=OUTPUT, **keys):
    return TreeConfig(name="t", tree={"type": "flat_rule", "output": output, "rule": {"rule": rule}, **keys})


def _unary(condition=OVER, **keys):
    return {"type": "unary", "condition": condition, "then": LEAF, **keys}


def _group(**nested):
    inner = {"type": "composite", "op": "or", "conditions": [OVER, OVER], **nested}
    return {"type": "composite", "op": "and", "conditions": [OVER, inner], "then": LEAF}


def _bands(*bands, **keys):
    return {"type": "cases", "op": "ranges", "feature": "x", "branches": [LEAF], "otherwise": 0,
            "conditions": [{"when": band, "then": 0} for band in bands], **keys}


@pytest.mark.parametrize("rule, keys", [
    (_unary(meta=None), {}),
    (_unary(meta={"label": "over"}), {}),
    (_unary(), {"parameters_col": "params", "use_optimized_execution": False, "output_fn": None}),
    (_group(id="c1"), {}),
    (_group(id="c1", then=None, otherwise=None), {}),
    (_bands({"min": 0, "max": 5}, strict_mode=False), {}),
], ids=["null meta", "meta", "decikit 0.3 settings", "id on a group", "editor nulls on a group", "strict_mode"])
def test_keys_older_documents_and_the_editor_save_still_load(rule, keys):
    assert _tree(rule, **keys).run({"x": 1.0})["b"] == "A"


def _canvas(data, output=OUTPUT):
    return TreeConfig(name="t", tree={
        "type": "ui-tree", "formatVersion": 3, "nodes": [{"id": "n", "position": {"x": 1, "y": 2}, "data": data}],
        "edges": [], "subtrees": [{"id": "n", "name": "S"}], "input_schema": [["x", "Float64"]], "output": output})


CASES = {"type": "cases", "feature": "x", "conditions": []}


@pytest.mark.parametrize("data", [
    {"type": "unary", "condition": OVER, "result_idx": -1},
    {**CASES, "op": "ranges", "strict": False, "result_idx": -1, "branches": []},
    {**CASES, "op": "isin", "strict": False, "case_sensitive": True, "match_type": "exact", "trim_whitespace": False},
    {**CASES, "op": "isin", "conditions": [{"min": None, "max": 5, "values": [1]}]},
    {"type": "composite", "op": "and", "conditions": [OVER], "strict": False, "feature": "", "condition": OVER},
    {"type": "leaf", "result_idx": -1, "condition": OVER, "op": "and", "conditions": []},
], ids=["leaf to unary", "leaf to cases", "string match to isin", "bands to isin", "cases to composite",
        "composite to leaf"])
def test_a_canvas_node_that_was_another_kind_still_loads(data):
    assert _canvas(data).run({"x": 1.0})["b"] == "D"


@pytest.mark.parametrize("data, key", [
    ({"type": "unary", "condition": OVER, "conditon": OVER}, "conditon"),
    ({**CASES, "op": "ranges", "conditions": [{"min": 0, "mx": 5}]}, "mx"),
    ({**CASES, "op": "isin", "branches": [LEAF]}, "branches"),
    ({"type": "unary", "condition": OVER, "then": LEAF}, "then"),
])
def test_a_canvas_node_with_a_key_no_node_reads_is_refused(data, key):
    with pytest.raises(pydantic.ValidationError, match=rf"{key}\s+Extra inputs are not permitted"):
        _canvas(data)


def test_a_flat_rule_document_loads_as_the_editor_saves_it():
    isin = {"id": "c", "type": "cases", "op": "isin", "strict": False, "feature": "x", "branches": [LEAF, None],
            "conditions": [{"when": {"values": [1]}, "then": 0}], "otherwise": 1}
    meta = {"name": "Rule 1", "position": {"x": 0, "y": 0}}
    doc = {"type": "prioritized_flat_rule", "mode": "first_match", "output": {**OUTPUT, "display_fmt": "${b}"},
           "rules": [{"meta": meta, "rule": isin},
                     {"meta": meta, "rule": {**LEAF, "id": "n", "editMode": False, "isCollapsed": True}}]}
    assert TreeConfig(name="t", tree=doc).run({"x": 1.0})["b"] == "A"


@pytest.mark.parametrize("mode", ["interpreted", "fused"])
@pytest.mark.parametrize("text", ["inf", "Infinity"])
def test_infinity_is_written_as_text_because_json_has_no_number_for_it(mode, text):
    output = {"data": [{"r": text}], "default": {"r": 0.0}, "dtypes": [["r", "Float64"]]}
    tree = _tree(_unary({"op": "between", "feature": "x", "min": "-inf", "max": text}), output)
    assert tree.run(pl.DataFrame({"x": [1.0]}), engine=mode)["r"].to_list() == [float("inf")]


def test_strict_mode_is_read_as_strict():
    gap = _bands({"min": 0, "max": 5}, {"min": 7, "max": 9})
    assert _tree({**gap, "strict_mode": False}).run({"x": 8.0})["b"] == "A"
    with pytest.raises(pydantic.ValidationError, match="not continuous in strict mode"):
        _tree({**gap, "strict_mode": True}).parameters()


@pytest.mark.parametrize("rule, key", [(_group(then=LEAF), "then"), (_unary(othrwise=LEAF), "othrwise")])
def test_a_key_the_tree_would_ignore_is_refused_by_name(rule, key):
    with pytest.raises(pydantic.ValidationError, match=rf"{key}\s+Extra inputs are not permitted"):
        _tree(rule)


@pytest.mark.parametrize("bands, message", [
    ([{"min": 5, "max": 5}], r"Range 0 is empty: its min=5 is not below its max=5"),
    ([{"min": 0}, {"min": 5, "max": 9}], r"Range 0 has no max, so it takes every value from 0 up and range 1 is never"),
])
def test_a_strict_band_that_can_never_match_is_refused(bands, message):
    with pytest.raises(pydantic.ValidationError, match=message):
        _tree(_bands(*bands)).parameters()
    _tree(_bands(*bands, strict=False)).parameters()


@pytest.mark.parametrize("change, where", [({"data": [{"b": "A", "bnad": "x"}]}, "row 0"),
                                           ({"default": {"b": "D", "bnad": "x"}}, "the default")])
def test_an_output_column_dtypes_does_not_declare_is_refused(change, where):
    with pytest.raises(pydantic.ValidationError, match=rf"output {where} has column\(s\) \['bnad'\].*declares \['b'\]"):
        _tree(_unary(), {**OUTPUT, **change})


@pytest.mark.parametrize("dtype, value, message", [
    ("Float64", True, "True is not a number"),
    ("Float64", "0.5", "'0.5' is not a number"),
    ("Int64", True, "True is not a number"),
    ("Int8", 300, "300, which does not fit Int8"),
    ("String", 7, "7 is not text"),
    ({"type": "Enum", "categories": ["lo", "hi"]}, "mid", r"'mid', which is not one of its categories \['lo', 'hi'\]"),
    ({"type": "List", "inner": "Float64"}, [1.0, True], "True is not a number"),
    ({"type": "List", "inner": [["code", "Int64"]]}, [{"code": "5"}], "column 'code': '5' is not a number"),
])
@pytest.mark.parametrize("mode", ["interpreted", "fused"])
def test_an_output_value_of_another_kind_than_its_column_is_refused(mode, dtype, value, message):
    with pytest.raises(ValueError, match=f"output column 'b'.*{message}"):
        Engine.resolve(mode)().bind(_tree(_unary(), {"data": [{"b": value}], "dtypes": [["b", dtype]]}))


@pytest.mark.parametrize("default", [True, "3"])
def test_a_parameters_block_default_that_is_not_a_number_is_refused(default):
    tree = _tree(_unary({**OVER, "threshold": {"param": "cut"}}),
                 parameters={"cut": {"type": "Float64", "default_value": default}})
    with pytest.raises(ValueError, match=f"the default of param 'cut': {default!r} is not a number"):
        tree.parameters()
