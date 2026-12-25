"""Text or a list a tree or table writes in a branch arm or a loop body, read by the step after it."""
import polars as pl
import pytest

from decikit.analytics.tables import DecisionTableConfig
from decikit.analytics.trees import TreeConfig
from decikit.pipeline import branch, flow, loop, step

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
ENGINES = ("interpreted", "stepped", "fused", "polars")


def rule(name: str, condition: dict, column: str, yes, no, dtype: str) -> TreeConfig:
    return TreeConfig.load({"type": "tree", "name": name, "tree": {
        "type": "flat_rule",
        "rule": {"rule": {"type": "unary", "condition": condition, "then": {"type": "leaf", "result_idx": 0}}},
        "output": {"data": [{column: yes}], "default": {column: no}, "dtypes": [[column, dtype]]}}})


# "HIGH" when n is 3, else "LOW".
BAND = {
    "tree": rule("band", {"op": ">", "feature": "n", "threshold": 2}, "band", "HIGH", "LOW", "String"),
    "table": DecisionTableConfig.load({
        "type": "decision_table", "name": "band", "columns": {"k": "Float64", "band": "String"},
        "rows": [{"k": 3.0, "band": "HIGH"}], "expression": {"type": "eq", "variable": "n", "value_column": "k"},
        "outputs": ["band"], "default": ["LOW"]})}
RATE = rule("rate", {"op": "string_match", "feature": "band", "patterns": ["HIGH"]}, "rate", 9.5, 5.0, "Float64")


@step(output="rate")
def rate_step(band: str) -> float:
    return 9.5 if band == "HIGH" else 5.0


def in_an_arm(*steps):
    def on(n: float) -> bool:
        return n > 0

    return flow(branch(on, flow(*steps, name="arm"), modifies=["rate"], name="b"), name="p")


def in_a_loop(*steps):
    def once(i: int) -> bool:
        return i < 1

    @step(output="i")
    def tick(i: int) -> int:
        return i + 1

    return flow(loop(once, flow(*steps, tick, name="body"), carries=["rate", "i"], max_iterations=3, name="l"), name="p")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("inside", [in_an_arm, in_a_loop])
@pytest.mark.parametrize("reader", [RATE, rate_step], ids=["tree", "step"])
@pytest.mark.parametrize("writer", BAND.values(), ids=BAND)
def test_the_text_a_tree_or_table_wrote_is_read_as_that_text(engine, inside, writer, reader):
    exe = inside(writer, reader).compile(engine)
    frame = pl.DataFrame({"n": [1.0, 3.0], "rate": [0.0, 0.0], "i": [0, 0]})
    assert exe.run(frame)["rate"].to_list() == [5.0, 9.5]
    assert [exe.run(r)["rate"] for r in frame.to_dicts()] == [5.0, 9.5]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_list_a_tree_wrote_is_read_as_that_list(engine):
    codes = rule("codes", {"op": ">", "feature": "n", "threshold": 2}, "codes", [7, 8], [1],
                 {"type": "List", "inner": "Int64"})

    @step(output="rate")
    def total(codes: list[int]) -> float:
        return float(sum(codes))

    frame = pl.DataFrame({"n": [1.0, 3.0], "rate": [0.0, 0.0]})
    assert in_an_arm(codes, total).run(frame, engine=engine)["rate"].to_list() == [1.0, 15.0]
