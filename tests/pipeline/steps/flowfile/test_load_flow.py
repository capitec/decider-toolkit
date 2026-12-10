"""A flow file (YAML or JSON) builds the same `Step` tree as the equivalent hand-written Python."""
import json

import polars as pl
import yaml

from decikit.pipeline.steps import branch, flow, loop
from decikit.pipeline._engine import step_map
from decikit.pipeline.steps.flowfile import load_flow
from decikit.pipeline.steps._configurable import ConfigurableStep
from decikit.analytics.trees import expr_condition
from decikit.lab.testing import assert_equivalent
from tests.pipeline.steps.flowfile import components as comp

FRAME = pl.DataFrame({
    "score": [60.0, 10.0], "limit": [100.0, 100.0], "balance": [90.0, 0.0], "is_adult": [True, False],
})


def _write(tmp_path, name, doc):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc) if name.endswith((".yaml", ".yml")) else json.dumps(doc))
    return path


def _assert_same_shape(loaded, hand, frame):
    assert_equivalent(loaded, frame)
    assert loaded.parameters().defaults() == hand.parameters().defaults()
    assert set(step_map(loaded)) == set(step_map(hand))


CREDIT_DOC = {
    "flow": "credit",
    "components": "tests.pipeline.steps.flowfile.components",
    "steps": [
        {"branch": "by_eligibility", "when": "eligible", "modifies": ["limit"],
         "then": [{"step": "full_limit"}], "else": [{"step": "no_limit"}]},
        {"branch": "by_cap", "when": {"expr": "limit > 4000"}, "modifies": ["limit"], "then": [{"step": "trim"}]},
        {"loop": "payoff", "while": {"expr": "balance > 0"}, "carries": ["balance"], "max": 10,
         "steps": [{"step": "pay"}]},
    ],
}


def _credit_hand_written():
    by_eligibility = branch(comp.eligible, comp.full_limit, comp.no_limit, modifies=["limit"], name="by_eligibility")
    by_cap = branch(expr_condition("limit > 4000", name="by_cap_when"), comp.trim, modifies=["limit"], name="by_cap")
    payoff = loop(expr_condition("balance > 0", name="payoff_while"), comp.pay, carries=["balance"],
                  max_iterations=10, name="payoff")
    return flow(by_eligibility, by_cap, payoff, name="credit")


def test_yaml_flow_matches_the_equivalent_python_flow(tmp_path):
    loaded = load_flow(_write(tmp_path, "flow.yaml", CREDIT_DOC))
    _assert_same_shape(loaded, _credit_hand_written(), FRAME)


def test_json_flow_matches_the_equivalent_python_flow(tmp_path):
    loaded = load_flow(_write(tmp_path, "flow.json", CREDIT_DOC))
    _assert_same_shape(loaded, _credit_hand_written(), FRAME)


COND_DOC = {
    "flow": "cond",
    "components": "tests.pipeline.steps.flowfile.components",
    "steps": [
        {"branch": "adult_branch", "when": "is_adult", "modifies": ["limit"], "then": [{"step": "full_limit"}]},
        {"branch": "cap_branch", "when": "over_cap", "modifies": ["limit"],
         "then": [{"step": "trim"}], "else": [{"step": "no_limit"}]},
    ],
}


def _cond_hand_written():
    adult_branch = branch("is_adult", comp.full_limit, modifies=["limit"], name="adult_branch")
    cap_branch = branch(comp.over_cap, comp.trim, comp.no_limit, modifies=["limit"], name="cap_branch")
    return flow(adult_branch, cap_branch, name="cond")


def test_bare_column_and_component_step_conditions(tmp_path):
    loaded = load_flow(_write(tmp_path, "flow.yaml", COND_DOC))
    _assert_same_shape(loaded, _cond_hand_written(), FRAME)


AS_DOC = {
    "flow": "as_reuse",
    "components": "tests.pipeline.steps.flowfile.components",
    "steps": [{"step": "full_limit"}, {"step": "full_limit", "as": "full_limit_again"}],
}


def test_as_runs_the_same_step_twice(tmp_path):
    loaded = load_flow(_write(tmp_path, "flow.yaml", AS_DOC))
    hand = flow(comp.full_limit, comp.full_limit.named("full_limit_again"), name="as_reuse")
    _assert_same_shape(loaded, hand, FRAME)


SCORECARD_DOC = {"type": "scorecard", "name": "card", "variables": [{
    "type": "scored", "variable_name": "age", "default": {"value": 0},
    "bins": [{"value": 5, "upper_bound": {"param": "young", "default": 25}},
             {"value": 10, "lower_bound": {"param": "young", "default": 25}}]}]}


def test_step_resolves_a_document_by_name(tmp_path):
    loaded = load_flow(_write(tmp_path, "flow.yaml", {"flow": "scoring", "steps": [{"step": "card"}]}),
                        documents={"card": SCORECARD_DOC})
    hand = flow(ConfigurableStep.load(SCORECARD_DOC), name="scoring")
    _assert_same_shape(loaded, hand, pl.DataFrame({"age": [20.0, 40.0]}))


def test_flow_reference_from_a_root_at_the_project_root(tmp_path):
    _write(tmp_path, "flows/sub.yaml",
           {"flow": "sub", "components": "tests.pipeline.steps.flowfile.components", "steps": [{"step": "full_limit"}]})
    path = _write(tmp_path, "flow.yaml",
                  {"flow": "credit", "components": "tests.pipeline.steps.flowfile.components", "steps": [{"flow": "sub"}]})
    loaded = load_flow(path)
    hand = flow(flow(comp.full_limit, name="sub"), name="credit")
    _assert_same_shape(loaded, hand, FRAME)


def test_flow_reference_from_a_root_inside_the_flows_directory(tmp_path):
    _write(tmp_path, "flows/sub.yaml",
           {"flow": "sub", "components": "tests.pipeline.steps.flowfile.components", "steps": [{"step": "full_limit"}]})
    path = _write(tmp_path, "flows/credit.yaml",
                  {"flow": "credit", "components": "tests.pipeline.steps.flowfile.components", "steps": [{"flow": "sub"}]})
    loaded = load_flow(path)
    hand = flow(flow(comp.full_limit, name="sub"), name="credit")
    _assert_same_shape(loaded, hand, FRAME)


def test_a_referenced_file_may_name_the_components_passed_as_an_argument(tmp_path):
    _write(tmp_path, "flows/sub.yaml",
           {"flow": "sub", "components": "tests.pipeline.steps.flowfile.components", "steps": [{"step": "full_limit"}]})
    path = _write(tmp_path, "flow.yaml", {"flow": "credit", "steps": [{"flow": "sub"}]})
    loaded = load_flow(path, components=comp)
    _assert_same_shape(loaded, flow(flow(comp.full_limit, name="sub"), name="credit"), FRAME)


def test_suppress_checks_keys_reach_the_origins(tmp_path):
    from decikit.pipeline._engine import to_ir

    doc = {
        "flow": "credit", "components": "tests.pipeline.steps.flowfile.components", "suppress_checks": ["DCD101"],
        "steps": [
            {"step": "eligible", "suppress_checks": ["int64_overflow"]},
            {"flow": "inner", "suppress_checks": ["shadowed_write"], "steps": [{"step": "full_limit"}]},
            {"branch": "b", "when": "eligible", "modifies": ["limit"], "suppress_checks": ["a"],
             "then": [{"step": "full_limit"}]},
            {"loop": "lp", "while": {"expr": "balance > 0"}, "carries": ["balance"], "max": 3,
             "suppress_checks": ["b"], "steps": [{"step": "pay"}]},
        ],
    }
    root = to_ir(load_flow(_write(tmp_path, "credit.yaml", doc)))
    assert root.origin.suppress_checks == ("DCD101",)
    by_path = {n.origin.path: n.origin.suppress_checks for n in _iter(root)}
    assert by_path["credit/eligible"] == ("int64_overflow",)
    assert by_path["credit/inner"] == ("shadowed_write",)
    assert by_path["credit/b"] == ("a",)
    assert by_path["credit/lp"] == ("b",)
    assert by_path["credit/inner/full_limit"] == ()


def _iter(root):
    from decikit.pipeline._engine.ir.nodes import iter_nodes

    return iter_nodes(root)


def test_inline_flow_matches_the_file(tmp_path):
    from decikit._tooling.serving._handler import _is_inline_flow

    path = _write(tmp_path, "flow.json", CREDIT_DOC)
    assert _is_inline_flow(json.dumps(CREDIT_DOC)) and not _is_inline_flow("flow.json")
    inline = load_flow(CREDIT_DOC, project_dir=tmp_path)
    assert set(step_map(inline)) == set(step_map(load_flow(path)))


def test_inline_flow_without_project_dir_resolves_from_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, "flow.json", CREDIT_DOC)
    assert set(step_map(load_flow(CREDIT_DOC))) == set(step_map(load_flow(path)))


def test_a_branch_node_takes_null_handling(tmp_path):
    doc = {"flow": "f", "components": "tests.pipeline.steps.flowfile.components",
           "steps": [{"branch": "b", "when": "maybe_eligible", "modifies": ["limit"], "null_handling": "otherwise",
                      "then": [{"step": "full_limit"}], "else": [{"step": "no_limit"}]}]}
    loaded = load_flow(_write(tmp_path, "f.yaml", doc))
    frame = pl.DataFrame({"score": [80.0, 20.0, None], "limit": [1.0, 1.0, 1.0]})
    assert assert_equivalent(loaded, frame)["limit"].to_list() == [1001.0, 0.0, 0.0]


def test_a_branch_node_routes_a_null_in_a_column_named_condition(tmp_path):
    doc = {"flow": "f", "components": "tests.pipeline.steps.flowfile.components",
           "steps": [{"branch": "b", "when": "is_eligible", "modifies": ["limit"], "null_handling": "otherwise",
                      "then": [{"step": "full_limit"}], "else": [{"step": "no_limit"}]}]}
    loaded = load_flow(_write(tmp_path, "f.yaml", doc))
    frame = pl.DataFrame({"is_eligible": [True, False, None], "limit": [1.0, 1.0, 1.0]})
    assert assert_equivalent(loaded, frame)["limit"].to_list() == [1001.0, 0.0, 0.0]
