"""Text that reaches an input read as a number is refused by name, never parsed: "0071" is not 71.0."""
import polars as pl
import pytest

from decikit.analytics.tables import DecisionTableConfig
from decikit.analytics.trees import TreeConfig
from decikit.pipeline import branch, each, flow, frame_step, missing_as, step
from decikit.pipeline._engine.boundary.errors import ArrowKindError
from decikit.pipeline.steps.scorecard import BoundBin, DefaultBin, ScorecardConfig, ScoredVariable

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
COMPILED = ("stepped", "fused", "polars")
ALL = ("interpreted", *COMPILED)


def is_north(postal):
    return postal == "0071"


def is_north_text(postal: str) -> bool:
    return postal == "0071"


def raw(x: float) -> str:
    return "12.5"


@step(outputs=["raw"])
def raw_or_null(x: float) -> str | None:
    return "12.5" if x > 10 else None


def province(postal) -> str:
    return postal[:2]


def twice(raw: float) -> float:
    return raw * 2


def whole(raw: int) -> int:
    return raw


def flag(raw: bool) -> bool:
    return raw


def is_big(x: float) -> bool:
    return x > 10


def fee(x: float) -> float:
    return x * 2


@step(outputs=["fee"])
def raised(fee: float, x: float) -> float:
    return fee + x


def text_fee(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(fee=pl.lit("0071"))


def edge(source: str, target: str, index: int) -> dict:
    return {"source": source, "target": target, "data": {"sourceIndex": index}}


def tree(feature_type: str, **match) -> TreeConfig:
    """`raw > 12`, then with `match` a string match on `seg`; any but a plain exact one is walked in Python."""
    nodes = [{"id": "root", "data": {"type": "unary", "condition": {"op": ">", "feature": "raw", "threshold": 12}}},
             {"id": "yes", "data": {"type": "leaf", "result_idx": 1}},
             {"id": "no", "data": {"type": "leaf", "result_idx": 0}}]
    edges = [edge("root", "yes", 0), edge("root", "no", 1)]
    features = {"raw": feature_type}
    if match:
        nodes.append({"id": "seg", "data": {"type": "unary", "condition": {
            "op": "string_match", "feature": "seg", "patterns": ["A"], **match}}})
        edges = [edge("root", "seg", 0), edge("root", "no", 1), edge("seg", "yes", 0), edge("seg", "no", 1)]
        features["seg"] = "str"
    return TreeConfig(name="node", feature_types=features, tree={
        "nodes": nodes, "edges": edges,
        "output": {"data": [{"hit": 0}, {"hit": 1}], "default": {"hit": -1}, "dtypes": [["hit", "Int64"]]}})


MATCHES = {"exact": {"match_type": "exact"}, "regex": {"match_type": "regex"},
           "caseless": {"match_type": "exact", "case_sensitive": False},
           "trimmed": {"match_type": "exact", "trim_whitespace": True}}
NODES = {"float-tree": tree("float"), "int-tree": tree("int")} | {
    f"{kind}-{name}-tree": tree(kind, **match) for kind in ("float", "int") for name, match in MATCHES.items()}
TABLE = DecisionTableConfig(name="node", columns={"at": "Float64", "pts": "Int64"}, rows=[{"at": 12.5, "pts": 5}],
                            expression={"type": "eq", "variable": "raw", "value_column": "at"}, outputs=["pts"], default=[-1])
SCORECARD = ScorecardConfig(name="node", output_name="score", variables=[ScoredVariable(
    variable_name="raw", bins=[BoundBin(value=10.0, upper_bound=40.0), BoundBin(value=20.0, lower_bound=40.0)],
    default=DefaultBin(value=0.0))])
NODES |= {"table": TABLE, "scorecard": SCORECARD}


def both(exe, record):
    """One run as a frame and one as a record, each as a callable."""
    return lambda: exe.run(pl.DataFrame([record])), lambda: exe.run(record)


@pytest.mark.parametrize("engine", COMPILED)
@pytest.mark.parametrize("value", ["0071", "abc", b"0071"])
def test_an_argument_without_an_annotation_refuses_text(engine, value):
    for run in both(flow(is_north, name="p").compile(engine), {"postal": value}):
        with pytest.raises(ArrowKindError, match="input 'postal' of step 'p/is_north' declares no type.*(0071|abc)"):
            run()


@pytest.mark.parametrize("engine", COMPILED)
@pytest.mark.parametrize("reader", [twice, whole, flag])
def test_an_argument_declared_a_number_refuses_the_text_another_step_wrote(engine, reader):
    for run in both(flow(raw, reader, name="p").compile(engine), {"x": 1.0}):
        with pytest.raises(ArrowKindError, match=f"input 'raw' of step 'p/{reader.__name__}' .*str '12.5'"):
            run()


@pytest.mark.parametrize("engine", ALL)
@pytest.mark.parametrize("node", NODES.values(), ids=NODES)
def test_a_tree_table_or_scorecard_refuses_text_for_a_number(engine, node):
    for run in both(flow(raw, node, name="p").compile(engine), {"x": 1.0, "seg": "A"}):
        with pytest.raises(ArrowKindError, match="input 'raw' of step 'p/node.* but got str '12.5'"):
            run()


@pytest.mark.parametrize("engine", ALL)
@pytest.mark.parametrize("match", MATCHES.values(), ids=MATCHES)
def test_a_tree_refuses_text_beside_a_null_and_still_takes_the_null(engine, match):
    exe = flow(raw_or_null, tree("float", **match), name="p").compile(engine)
    with pytest.raises(ArrowKindError, match="input 'raw' of step 'p/node' is declared float64 but got str '12.5'"):
        exe.run(pl.DataFrame({"x": [1.0, 20.0], "seg": ["A", "A"]}))
    assert exe.run(pl.DataFrame({"x": [1.0, 2.0], "seg": ["A", "A"]}))["hit"].to_list() == [0, 0]
    assert exe.run({"x": 1.0, "seg": "A"})["hit"] == 0


def test_a_function_step_run_in_python_receives_the_text(bind):
    exe = bind(flow(province, name="p"))
    assert exe.run(pl.DataFrame({"postal": ["0071", "0820"]}))["province"].to_list() == ["00", "08"]
    assert exe.run({"postal": "0071"})["province"] == "00"


@pytest.mark.parametrize("engine", ALL)
def test_the_annotation_the_error_asks_for_gives_the_right_answer(engine):
    exe = flow(is_north_text, name="p").compile(engine)
    assert exe.run(pl.DataFrame({"postal": ["0071", "0820"]}))["is_north_text"].to_list() == [True, False]
    assert exe.run({"postal": "0071"})["is_north_text"] is True


@pytest.mark.parametrize("engine", COMPILED)
def test_an_item_field_without_an_annotation_refuses_text(engine):
    exe = flow(each("homes", flow(is_north, name="home"), name="homes"), name="p").compile(engine)
    with pytest.raises(ArrowKindError, match="input 'postal' of step"):
        exe.run({"homes": [{"postal": "0071"}]})


@pytest.mark.parametrize("arm", [fee, raised])
def test_a_branch_keeps_text_on_the_rows_whose_arm_does_not_run(bind, arm):
    exe = bind(flow(frame_step(text_fee, writes=["fee"]), branch(is_big, arm, modifies=["fee"], name="b"), name="p"))
    assert exe.run(pl.DataFrame({"x": [1.0, 2.0]}))["fee"].to_list() == ["0071", "0071"]
    assert exe.run({"x": 1.0})["fee"] == "0071"


@pytest.mark.parametrize("engine", ["stepped", "fused"])
def test_a_branch_arm_reading_text_as_a_number_is_named(engine):
    exe = flow(frame_step(text_fee, writes=["fee"]), branch(is_big, raised, modifies=["fee"], name="b"),
               name="p").compile(engine)
    with pytest.raises(ArrowKindError, match="input 'fee' of step 'p/b/raised'"):
        exe.run(pl.DataFrame({"x": [1.0, 20.0]}))


def test_numbers_and_nulls_still_reach_an_argument_without_an_annotation(bind):
    def doubled(x=missing_as(0.5)):
        return x * 2

    exe = bind(flow(doubled, name="p"))
    assert exe.run(pl.DataFrame({"x": [1.5, None]}))["doubled"].to_list() == [3.0, 1.0]
    assert [exe.run({"x": x})["doubled"] for x in (1.5, 2, True, None)] == [3.0, 4, 2, 1.0]
