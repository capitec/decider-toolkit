"""Every one-key mistake in a stored document is refused: a misspelt key, `true` or a quoted number for a number."""
import copy
import warnings

import pytest

from decikit.pipeline.steps import ConfigurableStep, flow

OUTPUT = {"data": [{"g": "a", "n": 1}, {"g": "b", "n": 2}], "default": {"g": "z", "n": 0},
          "dtypes": [["g", "String"], ["n", "Int64"]]}
LEAVES = [{"type": "leaf", "result_idx": 0}, {"type": "leaf", "result_idx": 1}]

DOCUMENTS = {
    "v3": {"type": "tree", "name": "t", "feature_types": {"x": "int"}, "null_handling": "error", "path_output": "leaf",
           "tree": {
               "type": "v3-tree", "metadata": {"name": "n", "description": "d"},
               "parameters": {"hi": {"type": "Float64", "default_value": 3}},
               "nodes": [
                   {"id": "a", "position": {"x": 1, "y": 2}, "data": {"type": "unary", "condition": {
                       "op": ">", "feature": "x", "threshold": {"param": "hi"}}}},
                   {"id": "b", "data": {"type": "unary", "condition": {
                       "op": "string_match", "feature": "c", "patterns": ["x"], "match_type": "contains",
                       "case_sensitive": False, "trim_whitespace": True, "null_handling": "match"}}},
                   {"id": "l0", "data": LEAVES[0]}, {"id": "l1", "data": LEAVES[1]}],
               "edges": [{"id": "e1", "source": "a", "target": "l0", "data": {"sourceIndex": 0}},
                         {"id": "e2", "source": "a", "target": "b", "data": {"sourceIndex": 1}},
                         {"id": "e3", "source": "b", "target": "l1", "data": {"sourceIndex": [0]}}],
               "output": OUTPUT}},
    "flat": {"type": "tree", "name": "t", "tree": {
        "type": "prioritized_flat_rule", "mode": "all", "output": OUTPUT, "rules": [
            {"meta": {"name": "r1", "description": "d"}, "rule": {
                "type": "composite", "op": "and", "id": "c", "then": LEAVES[0], "otherwise": LEAVES[1],
                "conditions": [{"op": "between", "feature": "x", "min": 1, "max": 5},
                               {"op": "isin", "feature": "y", "values": [1, 2]}]}},
            {"meta": {"name": "r2"}, "rule": {
                "type": "cases", "op": "ranges", "feature": "s", "end_logic": "upper_inclusive", "strict": True,
                "conditions": [{"when": {"max": 10}, "then": 0}, {"when": {"min": 10}, "then": 1}],
                "otherwise": 2, "branches": [*LEAVES, None]}}]}},
    "table": {"type": "decision_table", "name": "p",
              "columns": {"k": "String", "lo": "Float64", "hi": "Float64", "rate": "Float64"},
              "rows": {"data": [{"k": "a", "lo": 0.0, "hi": 5.0, "rate": 1.0}, {"k": "a", "lo": 5.0, "hi": 9.0, "rate": 2.0}]},
              "expression": {"type": "and", "expressions": [
                  {"type": "eq", "variable": "kk", "value_column": "k"},
                  {"type": "between", "variable": "v", "lower_bound_column": "lo", "upper_bound_column": "hi",
                   "mode": "upper_inclusive", "allow_gaps": True}]},
              "outputs": ["rate"], "default": [0.5]},
    "scorecard": {"type": "scorecard", "name": "c", "output_name": "tot", "variables": [
        {"type": "adjusted", "scale": 2.0, "offset": 1.0, "variable_output_name": "adj", "variable": {
            "type": "scored", "variable_name": "age", "strict": False, "nan_handling": "error", "value_output_name": "age_p",
            "bins": [{"value": 5, "upper_bound": 25, "name": "young"}, {"value": 10, "lower_bound": 25},
                     {"value": 1, "items": [99]}],
            "default": {"value": 0, "name": "d"}, "missing": {"value": 3}}},
        {"type": "constant", "score": 600, "output_name": "base"}]},
}

# What only the editor reads, a param nothing refers to any more, and a category that is text as well as it is a number.
LAYOUT = {f"nodes.0.position{k}" for k in ("", ".x", ".y")}
ACCEPTED = {
    ("v3", "key"): LAYOUT | {"metadata.name", "metadata.description", "parameters.hi",
                             "edges.0.id", "edges.1.id", "edges.2.id"},
    ("v3", "true"): LAYOUT, ("v3", "text"): LAYOUT,
    ("scorecard", "text"): {"variables.0.variable.bins.2.items.0"},
}


def _places(value, path=()):
    for key, item in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
        yield (*path, key), item
        yield from _places(item, (*path, key))


def _edited(document, path, edit):
    changed = holder = copy.deepcopy(document)
    for key in path[:-1]:
        holder = holder[key]
    edit(holder, path[-1])
    return changed


def _loads(document):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            flow(ConfigurableStep.load(document), name="f").compile("interpreted")
        except ValueError:
            return False
    return True


MISTAKES = {
    "key": (lambda key, _: isinstance(key, str), lambda holder, key: holder.__setitem__(f"{key}x", holder.pop(key))),
    "true": (lambda _, value: type(value) in (int, float), lambda holder, key: holder.__setitem__(key, True)),
    "text": (lambda _, value: type(value) in (int, float), lambda holder, key: holder.__setitem__(key, str(holder[key]))),
}


@pytest.mark.parametrize("mistake", MISTAKES)
@pytest.mark.parametrize("name", DOCUMENTS)
def test_a_one_key_mistake_in_a_stored_document_is_refused(name, mistake):
    document, (applies, edit) = DOCUMENTS[name], MISTAKES[mistake]
    assert _loads(document)
    missed = {".".join(map(str, path)).removeprefix("tree.") for path, value in _places(document)
              if applies(path[-1], value) and _loads(_edited(document, path, edit))}
    assert missed <= ACCEPTED.get((name, mistake), set())
