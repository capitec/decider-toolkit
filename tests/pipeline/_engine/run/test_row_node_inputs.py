"""A tree or table reads what an earlier step wrote as its own declared type, whatever type it was written in."""
from decimal import Decimal

import polars as pl
import pytest

from decikit.analytics.tables import DecisionTableConfig
from decikit.analytics.trees import TreeConfig, expr_condition
from decikit.exceptions import NotIntegralError, WiringError
from decikit.pipeline import allow_fallback, branch, each, flow, frame_step, loop, step

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
ALL = ("interpreted", "stepped", "fused", "polars")


def tree(condition: dict, **more) -> TreeConfig:
    return TreeConfig.load({"type": "tree", "name": "node", "tree": {
        "type": "flat_rule",
        "rule": {"rule": {"type": "unary", "condition": condition, "then": {"type": "leaf", "result_idx": 0}}},
        "output": {"data": [{"hit": 1}], "default": {"hit": 0}, "dtypes": [["hit", "Int64"]]}}, **more})


def table(dtype: str, value) -> DecisionTableConfig:
    return DecisionTableConfig.load({
        "type": "decision_table", "name": "node", "columns": {"k": dtype, "hit": "Int64"}, "rows": [{"k": value, "hit": 1}],
        "expression": {"type": "eq", "variable": "x", "value_column": "k"}, "outputs": ["hit"], "default": [0]})


IS_TRUE, IS_FALSE = tree({"op": "is_true", "feature": "x"}), tree({"op": "is_false", "feature": "x"})
ABOVE_2 = tree({"op": ">", "feature": "x", "threshold": 2}, feature_types={"x": "int"})
TEXT = {"tree": tree({"op": "string_match", "feature": "x", "patterns": ["5"]}), "table": table("String", "5"),
        "regex": tree({"op": "string_match", "feature": "x", "patterns": ["5"], "match_type": "regex"})}


@step(output="x")
def flag(n: float) -> int:
    return 2 if n > 2 else 0   # any number but 0 is true, as in an Int64 column


@step(output="x")
def flag_or_null(n: float) -> int | None:
    return None if n > 3 else 1 if n > 2 else 0


@step(output="x")
def untyped(n: float):
    return n


@step(output="x")
@allow_fallback
def untyped_in_python(n: float):
    return float("{:.1f}".format(n))


def writes_x(value) -> object:
    return frame_step(lambda df: df.with_columns(x=value), reads=["n"], writes=["x"], name="load")


FROM_FRAME = writes_x((pl.col("n") > 2).cast(pl.Int64))


def is_big(n: float) -> bool:
    return n > 2


def never(n: float) -> bool:
    return n > 100


@step(output="hit")
def unscored(n: float) -> int:
    return -1


def hits(pipeline, engine: str, n: list) -> list:
    """The `hit` column over a frame, checked against each of its rows run as a record."""
    exe = pipeline.compile(engine)
    df = pl.DataFrame({"n": n}, schema={"n": pl.Float64})
    out = exe.run(df)["hit"].to_list()
    assert [exe.run(r)["hit"] for r in df.to_dicts()] == out
    return out


@pytest.mark.parametrize("engine", ALL)
@pytest.mark.parametrize("node, expected", [
    (IS_TRUE, [0, 0, 1]), (IS_FALSE, [1, 1, 0]), (table("Boolean", True), [0, 0, 1]),
    (table("Boolean", False), [1, 1, 0]), (expr_condition("not x", name="hit"), [1, 1, 0])],
    ids=["is_true", "is_false", "table-true", "table-false", "expr"])
@pytest.mark.parametrize("writer", [flag, FROM_FRAME, flow(writes_x(0), branch(is_big, flag, modifies=["x"], name="b"), name="f")],
                         ids=["step", "frame", "branch"])
def test_an_int_flag_is_a_bool_feature(engine, writer, node, expected):
    assert hits(flow(writer, node, name="p"), engine, [1.0, 2.0, 3.0]) == expected


@pytest.mark.parametrize("engine", ALL)
def test_a_null_int_flag_is_a_null_bool_feature(engine):
    assert hits(flow(flag_or_null, IS_FALSE, name="p"), engine, [1.0, 3.0, 4.0]) == [1, 0, 0]


@pytest.mark.parametrize("engine", ALL)
def test_an_int_flag_beside_other_features(engine):
    def seen(n: float) -> bool:
        return n < 3

    def channel(n: float) -> str:
        return "web" if n > 1 else "branch"

    tests = [{"op": "is_true", "feature": "x"}, {"op": "is_true", "feature": "seen"},
             {"op": "string_match", "feature": "channel", "patterns": ["web"]}, {"op": "<", "feature": "n", "threshold": 4}]
    node = tree({}, tree={
        "nodes": [{"id": "root", "data": {"type": "composite", "op": "and", "conditions": tests}},
                  {"id": "yes", "data": {"type": "leaf", "result_idx": 0}}],
        "edges": [{"source": "root", "target": "yes", "data": {"sourceIndex": 0}}],
        "output": {"data": [{"hit": 1}], "default": {"hit": 0}, "dtypes": [["hit", "Int64"]]}})
    assert hits(flow(flag, seen, channel, node, name="p"), engine, [1.0, 2.5, 3.0]) == [0, 1, 0]


@pytest.mark.parametrize("engine", ALL)
@pytest.mark.parametrize("writer", [untyped, untyped_in_python, writes_x(pl.col("n"))], ids=["compiled", "python", "frame"])
def test_a_float_nobody_declared_is_an_int_feature_only_when_whole(engine, writer):
    pipeline = flow(writer, ABOVE_2, name="p")
    assert hits(pipeline, engine, [1.0, 2.0, 3.0]) == [0, 0, 1]
    for bad in (2.5, float("nan"), float("inf")):
        for data in (pl.DataFrame({"n": [1.0, bad]}), {"n": bad}):
            with pytest.raises(NotIntegralError, match="input 'x'.* is declared int but got"):
                pipeline.compile(engine).run(data)


@pytest.mark.parametrize("node", TEXT.values(), ids=TEXT)
@pytest.mark.parametrize("kind", [int, float, bool])
def test_a_number_a_step_declares_is_no_text_feature(node, kind):
    def number(n: float):
        return kind(n)

    number.__annotations__["return"] = kind
    with pytest.raises(WiringError, match=f"p/node reads 'x' as str, but p/number writes it as {kind.__name__}"):
        flow(step(number, output="x"), node, name="p").compile("interpreted")


@pytest.mark.parametrize("engine", ALL)
@pytest.mark.parametrize("node", TEXT.values(), ids=TEXT)
@pytest.mark.parametrize("writer", [untyped, untyped_in_python, writes_x(pl.lit(5.0)), writes_x(pl.lit(5))],
                         ids=["compiled", "python", "float", "int"])
def test_a_number_nobody_declared_is_no_text_feature(engine, node, writer):
    exe = flow(writer, node, name="p").compile(engine)
    for data in (pl.DataFrame({"n": [5.0]}), {"n": 5.0}):
        with pytest.raises(TypeError, match="'x'.* is a string input"):
            exe.run(data)


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
@pytest.mark.parametrize("node", TEXT.values(), ids=TEXT)
def test_a_column_of_nulls_is_a_null_text_feature(engine, node):
    assert hits(flow(writes_x(pl.lit(None)), node, name="p"), engine, [1.0, 2.0]) == [0, 0]


# In a branch arm or a loop body the node shares one kernel with the steps around it.

@pytest.mark.parametrize("engine", ALL)
@pytest.mark.parametrize("writer", [flag, untyped, FROM_FRAME], ids=["int", "untyped", "frame"])
@pytest.mark.parametrize("inside", [False, True])
def test_an_int_flag_in_a_branch_arm(engine, writer, inside):
    def doubled(x: bool, hit: int) -> int:
        return hit * 10 + x   # a function step gets the flag as it was written

    arm = flow(IS_TRUE, step(doubled, output="hit"), name="arm")
    if inside and writer is not FROM_FRAME:
        pipeline = flow(unscored, branch(is_big, flow(writer, arm, name="a"), modifies=["hit"], name="b"), name="p")
    else:
        pipeline = flow(unscored, writer, branch(is_big, arm, modifies=["hit"], name="b"), name="p")
    value = {flag: 2, untyped: 3, FROM_FRAME: 1}[writer]
    assert hits(pipeline, engine, [1.0, 3.0]) == [-1, 10 + value]


@pytest.mark.parametrize("engine", ALL)
def test_an_int_flag_a_loop_carries(engine):
    @step(output="x")
    def more(n: float, hit: int) -> int:
        return 1 if hit < n else 0

    @step(output="hit")
    def count(hit: int) -> int:
        return hit + 1

    search = loop(expr_condition("not not x", name="go"), flow(count, more, name="body"), carries=["hit", "x"],
                  max_iterations=9, name="l")
    start = flow(step(lambda n: 0, output="hit", name="zero"), step(lambda n: 1, output="x", name="one"), name="start")
    assert hits(flow(start, search, name="p"), engine, [1.0, 3.0]) == [1, 3]


@pytest.mark.parametrize("engine", ALL)
@pytest.mark.parametrize("node", [ABOVE_2, TEXT["tree"], TEXT["table"]], ids=["int", "text", "table"])
@pytest.mark.parametrize("writer", [untyped, untyped_in_python, writes_x(pl.col("n"))], ids=["compiled", "python", "frame"])
def test_a_value_the_node_cannot_read_on_rows_whose_arm_does_not_run(engine, node, writer):
    if engine == "polars" and writer not in (untyped, untyped_in_python):
        pytest.skip("the polars engine checks a frame step's column as it checks an input column, for every row")
    pipeline = flow(unscored, writer, branch(never, node, modifies=["hit"], name="b"), name="p")
    assert hits(pipeline, engine, [1.5, 3.5]) == [-1, -1]


@pytest.mark.parametrize("engine", ALL)
def test_an_int_flag_inside_an_each(engine):
    @step(output="x")
    def dear(price: float) -> int:
        return 1 if price > 2 else 0

    home = flow(dear, IS_TRUE, name="home")
    exe = flow(each("homes", home, name="homes"), name="p").compile(engine)
    homes = [{"price": 1.0}, {"price": 3.0}]
    assert [h["hit"] for h in exe.run({"homes": homes})["homes"]] == [0, 1]
    assert [h["hit"] for h in exe.run(pl.DataFrame({"homes": [homes]}))["homes"][0]] == [0, 1]


@pytest.mark.parametrize("engine", ALL)
def test_a_decimal_nobody_declared_is_a_float_variable(engine):
    @step(output="x")
    @allow_fallback
    def rate(n: float):
        return Decimal(str(n))

    assert hits(flow(rate, table("Float64", 0.1), name="p"), engine, [0.1, 0.2]) == [1, 0]
