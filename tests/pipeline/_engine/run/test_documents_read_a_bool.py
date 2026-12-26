"""A tree, table, scorecard or expression compares the true/false value a step wrote with 0 or 1, on every engine."""
import polars as pl
import pytest

from decikit.analytics.tables import DecisionTableConfig
from decikit.analytics.trees import TreeConfig, expr_condition
from decikit.pipeline import branch, each, flow, frame_step, loop, step
from decikit.pipeline.steps.scorecard import ScorecardConfig

ENGINES = ("interpreted", "stepped", "fused", "polars")
ROWS = [{"x": 5.0}, {"x": -5.0}, {"x": 0.0}]


def flag(x: float) -> bool | None:
    return None if x == 0.0 else x > 0.0


def sure(x: float) -> bool:
    return x > 0.0


def tree(condition, **settings):
    rule = {"type": "unary", "condition": condition, "then": {"type": "leaf", "result_idx": 0}}
    output = {"data": [{"r": 1.0}], "default": {"r": 0.0}, "dtypes": [["r", "Float64"]]}
    return TreeConfig(name="t", tree={"type": "flat_rule", "output": output, "rule": {"rule": rule}}, **settings)


def table(kind, *rows):
    return DecisionTableConfig.load({
        "type": "decision_table", "name": "t", "columns": {"k": kind, "r": "Float64"}, "outputs": ["r"], "default": [0.0],
        "rows": [{"k": k, "r": r} for k, r in rows], "expression": {"type": "eq", "variable": "flag", "value_column": "k"}})


CARD = ScorecardConfig.load({"type": "scorecard", "name": "t", "output_name": "r", "variables": [{
    "type": "scored", "variable_name": "flag", "default": {"value": 3.0}, "missing": {"value": 5.0},
    "bins": [{"value": 1.0, "items": [1]}, {"value": 2.0, "items": [0]}]}]})
SUM = {"type": "computed", "expression": "flag * 500 + x"}

# The answers for a flag that is true, false and null.
DOCUMENTS = {
    "tree ==": (tree({"op": "==", "feature": "flag", "threshold": 1}), [1.0, 0.0, 0.0]),
    "tree <": (tree({"op": "<", "feature": "flag", "threshold": 0.5}), [0.0, 1.0, 0.0]),
    "tree isin": (tree({"op": "isin", "feature": "flag", "values": [0]}), [0.0, 1.0, 0.0]),
    "tree int": (tree({"op": "==", "feature": "flag", "threshold": 1}, feature_types={"flag": "int"}), [1.0, 0.0, 0.0]),
    "computed": (tree({"op": ">", "feature": SUM, "threshold": 100}), [1.0, 0.0, 0.0]),
    "expression": (expr_condition("flag == 0", name="r"), [False, True, False]),
    "table int": (table("Int64", (1, 7.0), (0, 8.0)), [7.0, 8.0, 0.0]),
    "table float": (table("Float64", (1.0, 7.0), (0.0, 8.0)), [7.0, 8.0, 0.0]),
    "scorecard": (CARD, [1.0, 2.0, 5.0]),
}


@pytest.fixture(params=ENGINES)
def engine(request):
    return request.param


def answers(pipeline, engine, rows=ROWS):
    exe = pipeline.compile(engine)
    out = exe.run(pl.DataFrame(rows))["r"].to_list()
    assert [exe.run(dict(r))["r"] for r in rows] == out
    return out


@pytest.mark.parametrize("name", DOCUMENTS)
def test_a_document_reads_the_true_or_false_a_step_wrote_as_1_or_0(engine, name):
    document, want = DOCUMENTS[name]
    assert answers(flow(flag, document, name="p"), engine) == want
    assert answers(flow(step(sure, output="flag"), document, name="p"), engine, ROWS[:2]) == want[:2]


@pytest.mark.parametrize("name", DOCUMENTS)
def test_it_does_so_for_a_bool_from_a_frame_step_a_branch_a_loop_or_an_item(engine, name):
    document, want = DOCUMENTS[name]

    def more(x: float) -> bool:
        return x > 100.0

    def missing(x: float) -> bool | None:
        return None

    load = frame_step(lambda df: df.with_columns(flag=pl.when(pl.col("x") != 0).then(pl.col("x") > 0)), name="load", reads={"x": float},
                      writes={"flag": bool | None})
    merged = branch(sure, step(flag), step(flag, name="again"), modifies=["flag"], name="b")
    carried = flow(step(missing, output="flag"), loop(more, step(flag), carries=["flag"], max_iterations=2, name="l"), name="c")
    assert answers(flow(load, document, name="p"), engine) == want
    assert answers(flow(merged, document, name="p"), engine) == want
    assert answers(flow(carried, document, name="p"), engine) == [want[2]] * 3   # the loop never runs
    items = each("items", flow(flag, document, name="one"), name="e", output="r")
    for count in (1, 600):   # one item at a time, and the items as columns
        rows = [{"items": ROWS * count}]
        got = answers(flow(items, name="p"), engine, rows)
        assert [i["r"] for i in got[0]] == want * count


def test_a_step_still_may_not_read_a_bool_as_a_number():
    from decikit.exceptions import WiringError

    def points(flag: float) -> float:
        return flag

    with pytest.raises(WiringError, match="p/points reads 'flag' as float, but p/flag writes it as bool"):
        flow(flag, points, name="p").compile("fused")
