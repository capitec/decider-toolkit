"""A step declaring text, a date or a time gets that or a refusal, never a number or a date that compares unequal."""
import datetime as dt
import enum
from typing import Literal

import polars as pl
import pytest

from decikit.analytics.tables import DecisionTableConfig
from decikit.analytics.trees import TreeConfig
from decikit.pipeline._engine import Engine
from decikit.pipeline._engine.boundary.errors import ArrowKindError
from decikit.pipeline.steps import each, flow, frame_step
from decikit.pipeline.steps.scorecard import PointsStep
from decikit.types import Text

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
DAY, MIDNIGHT, TEN = dt.date(2024, 1, 1), dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 1, 10)


@pytest.fixture(params=["interpreted", "stepped", "fused", "polars"])
def bind(request):
    return lambda step: Engine.resolve(request.param)().bind(step)


def text(x: str) -> bool:
    return x == "71"


def maybe_text(x: str | None) -> bool:
    return x == "71"


def choice(x: Literal["71", "72"]) -> bool:
    return x == "71"


def choice_or_none(x: Literal["71"] | None) -> bool:
    return x == "71"


class Code(str, enum.Enum):
    a = "71"


def member(x: Code) -> bool:
    return x == Code.a


def day(x: dt.date) -> bool:
    return x == DAY


def moment(x: dt.datetime) -> bool:
    return x == MIDNIGHT


def clock(x: dt.time) -> bool:
    return x == dt.time(10)


def term(x: dt.timedelta) -> bool:
    return x == dt.timedelta(days=1)


REFUSED = [(text, 71, "str"), (text, 71.0, "str"), (text, True, "str"), (text, DAY, "str"),
           (text, b"71", "str"), (maybe_text, 71, "str"), (choice, 71, "str"),
           (choice_or_none, 71, "str"), (member, 71, "str"),
           (day, 19723, "date"), (day, "2024-01-01", "date"), (day, TEN, "date"),
           (moment, 1704067200, "datetime"), (moment, "2024-01-01", "datetime"),
           (clock, "10:00", "time"), (term, 1, "timedelta")]
WRONG = pytest.mark.parametrize("step, value, kind", REFUSED, ids=[f"{s.__name__}-{v!r}" for s, v, _ in REFUSED])


@WRONG
def test_a_value_of_another_type_is_refused_in_a_frame_and_a_record(bind, step, value, kind):
    exe = bind(flow(step, name="p"))
    with pytest.raises(ArrowKindError, match=f"^input 'x'( \\(row 0\\))? is declared {kind} but got "):
        exe.run(pl.DataFrame({"x": [value, value]}))
    with pytest.raises(ArrowKindError, match=f"^input 'x' is declared {kind} but got "):
        exe.run({"x": value})


@pytest.mark.parametrize("step, value", [(day, MIDNIGHT), (day, MIDNIGHT.replace(tzinfo=dt.timezone.utc)), (moment, DAY)])
def test_a_date_and_its_midnight_are_the_same_day(bind, step, value):
    exe, name = bind(flow(step, name="p")), step.__name__
    frame = pl.DataFrame({"x": [value, value]})
    out = exe.run(frame)
    assert out[name].to_list() == [True, True]
    assert out["x"].equals(frame["x"])   # the reply echoes the column as it came
    assert exe.run({"x": value}) == {"x": value, name: True}


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, pl.Enum(["71", "a"]), pl.Object])
def test_every_column_of_text_is_read(bind, dtype):
    assert bind(flow(text, name="p")).run(pl.DataFrame({"x": pl.Series(["71", "a"], dtype=dtype)}))["text"].to_list() \
        == [True, False]


@pytest.mark.parametrize("dtype", [pl.Null, pl.Int64, pl.String])
def test_a_column_of_nulls_holds_no_value_of_the_wrong_type(bind, dtype):
    out = bind(flow(maybe_text, name="p")).run(pl.DataFrame({"x": pl.Series([None] * 40, dtype=dtype)}))
    assert out["maybe_text"].to_list() == [False] * 40


def test_an_all_null_number_column_reads_as_missing_text_in_a_kernel(bind):
    def length(x: Text | None) -> float:
        return float(len(x))

    out = bind(flow(length, name="p")).run(pl.DataFrame({"x": pl.Series([None] * 40, dtype=pl.Int64)}))
    assert out["length"].to_list() == [0.0] * 40


@pytest.mark.parametrize("copies", [1, 700], ids=["python-path", "vectorised-path"])
def test_an_item_field_is_checked_on_every_each_path(bind, copies):
    def run(step, value):
        exe = bind(flow(each("items", flow(step, name="item"), name="items"), name="p"))
        out = exe.run(pl.DataFrame({"items": [[{"x": value}] * copies, [{"x": value}] * copies]}))
        return out.to_series(-1)[0][0][step.__name__]

    assert run(text, "71") and run(day, MIDNIGHT) and run(moment, DAY)
    for step, value, kind in ((text, 71, "str"), (day, TEN, "date")):
        with pytest.raises(ArrowKindError, match=f"^item field 'x' of p/items .*is declared {kind} but got"):
            run(step, value)


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
def test_an_input_beside_a_frame_step_is_checked(engine):
    @frame_step(reads=[], writes={"y": int})
    def counts(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(y=pl.lit(1))

    exe = flow(counts, day, name="p").compile(engine)
    assert exe.run(pl.DataFrame({"x": [MIDNIGHT]}))["day"].to_list() == [True] and exe.run({"x": MIDNIGHT})["day"] is True
    exe = flow(counts, text, name="p").compile(engine)
    for data in (pl.DataFrame({"x": [71]}), {"x": 71}):
        with pytest.raises(ArrowKindError, match="^input 'x' is declared str but got int 71"):
            exe.run(data)


def test_a_column_a_str_and_a_bytes_step_read_holds_text(bind):
    def raw(x: bytes) -> bool:
        return x == b"71"

    exe = bind(flow(raw, text, name="p"))
    assert exe.run(pl.DataFrame({"x": ["71"]})).select("raw", "text").row(0) == (True, True)
    with pytest.raises(ArrowKindError, match="^input 'x'.* is declared str but got bytes"):
        exe.run(pl.DataFrame({"x": [b"71"]}))


LEVELS = PointsStep.model_validate({"name": "card", "variables": [
    {"type": "scored", "variable_name": "x", "default": {"value": -1},
     "bins": [{"value": 7, "items": ["71", "true"]}, {"value": 9, "items": [-999]}]}]})


@pytest.mark.parametrize("value, points", [("71", 7), (True, 7), (-999, 9), (71, -1)])
def test_a_scorecard_of_text_levels_still_takes_a_bool_and_a_special_code(value, points):
    for engine in ("interpreted", "stepped", "fused", "polars"):
        exe = Engine.resolve(engine)().bind(LEVELS)
        assert exe.run(pl.DataFrame({"x": [value]}))["x_score"].to_list() == [points], engine
        assert exe.run({"x": value})["x_score"] == points, engine


def test_a_step_beside_a_scorecard_still_gets_only_text(bind):
    for steps in ((LEVELS, text), (text, LEVELS)):
        with pytest.raises(ArrowKindError, match="^input 'x'.* is declared str but got bool True"):
            bind(flow(*steps, name="p")).run(pl.DataFrame({"x": [True]}))


TREE = TreeConfig(name="tree", tree={
    "type": "flat_rule",
    "rule": {"rule": {"type": "unary", "condition": {"op": "string_match", "feature": "x", "patterns": ["71"]},
                      "then": {"type": "leaf", "result_idx": 0}}},
    "output": {"data": [{"hit": 1}], "default": {"hit": 0}, "dtypes": [["hit", "Int64"]]}})
TABLE = DecisionTableConfig(name="table", columns={"key": "String", "hit": "Int64"}, rows=[{"key": "71", "hit": 1}],
                            expression={"type": "eq", "variable": "x", "value_column": "key"}, outputs=["hit"], default=[0])


@pytest.mark.parametrize("beside", [TREE, TABLE], ids=["tree", "table"])
def test_a_tree_or_table_beside_a_scorecard_still_gets_only_text(bind, beside):
    for steps in ((beside, LEVELS), (LEVELS, beside)):
        exe = bind(flow(*steps, name="p"))
        assert exe.run(pl.DataFrame({"x": ["71", "a"]})).select("hit", "x_score").rows() == [(1, 7), (0, -1)]
        assert exe.run({"x": "71"}) == {"x": "71", "hit": 1, "x_score": 7, "score": 7}
        for data in (pl.DataFrame({"x": [71, 72]}), {"x": 71}):
            with pytest.raises(ArrowKindError, match="^input 'x'.* is declared str but got int 71"):
                exe.run(data)
