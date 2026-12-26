"""Every value has a declared type, and a read has its writer's, or the pipeline does not build."""
import datetime as dt
from typing import Any, Iterable, Literal, Mapping, NewType, Sequence, TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.analytics.tables import DecisionTableConfig
from decikit.exceptions import WiringError
from decikit.lab import checks, describe
from decikit.pipeline import branch, each, flow, frame_step, loop, missing_as, param, step
from decikit.pipeline._engine.wiring import resolve
from decikit.pipeline.config import JsonFileStore
from decikit.serving import RequestHandler
from decikit.types import Columnar, Currency, Decimal, Struct, Text

ENGINES = ("interpreted", "stepped", "fused", "polars")


class Item(TypedDict):
    price: float


class Other(TypedDict):
    price: int


class Wide(TypedDict):
    price: float
    qty: int


class Page[T](TypedDict):
    rows: T


type Rate = float
type Goods = Item
type MaybeRate = float | None
type Rows[T] = list[T]
Score = NewType("Score", int)


def writer(annotation, name="v"):
    def write(seed: float) -> annotation:
        return None

    return step(write, name=f"write_{name}", output=name)


def reader(annotation, name="v", label="read"):
    def read(v: annotation) -> int:
        return 1

    return step(read, name=label, output=label).relabel(reads={"v": name})


def problem(*steps, **emit):
    with pytest.raises(WiringError) as error:
        resolve(flow(*steps, name="p"))
    return str(error.value)


# ---- what counts as declared

DECLARED = [float, int | None, Literal["a", "b"], Literal[1, 2], str, Text, bytes, Struct[Item], Columnar[Item], Item, list, dict,
            dict[str, Any], list[Item], list[float | None], dt.date, Currency, Decimal[18, 2] | None, Rate, MaybeRate, Score]
UNDECLARED = [Any, object, int | str, int | str | None, Literal["a", 1], None]


@pytest.mark.parametrize("annotation", DECLARED, ids=str)
def test_a_type_that_says_what_the_value_is_counts(annotation):
    resolve(flow(reader(annotation), writer(annotation, "w"), name="p"))


@pytest.mark.parametrize("annotation", UNDECLARED, ids=str)
def test_a_type_that_does_not_is_refused_on_an_argument_and_on_an_output(annotation):
    assert "p/read: argument 'v' " in problem(reader(annotation))
    assert "p/write_v: output 'v' " in problem(writer(annotation))


def test_a_literal_holding_none_is_refused_and_the_message_writes_it_as_an_optional():
    said = "is declared Literal['a', 'b', None], which is not one type; write its type, for example "
    assert problem(reader(Literal["a", "b", None])) == f"p/read: argument 'v' {said}`v: Literal['a', 'b'] | None`"
    assert problem(writer(Literal["a", "b", None])) == f"p/write_v: output 'v' {said}`-> Literal['a', 'b'] | None`"


def test_a_missing_annotation_is_refused_and_the_message_writes_the_type_its_writer_declares():
    def ratio(debt, income: float) -> float:
        return debt / income

    def label(ratio: float):
        return "high" if ratio > 0.4 else "low"

    def fee(income: float) -> Currency | None:
        return None

    def share(fee) -> float:
        return 1.0

    assert problem(ratio, label) == (
        "2 type problems in this pipeline:\n"
        "  p/ratio: argument 'debt' has no type; write its type, for example `debt: float`\n"
        "  p/label: output 'label' has no type; write its type, for example `-> float`")
    assert problem(fee, share) == "p/share: argument 'fee' has no type; write `fee: Currency | None`, as p/fee writes it"


def test_a_fill_or_a_required_param_does_not_say_the_type_and_a_params_default_does():
    def filled(x=missing_as(0.0)) -> float:
        return x

    def required(k=param(required=True)) -> float:
        return k

    def capped(x: float, cap=param(5.0)) -> float:
        return min(x, cap)

    assert problem(filled) == "p/filled: argument 'x' has no type; write its type, for example `x: float`"
    assert problem(required) == "p/required: argument 'k' has no type; write its type, for example `k: float`"
    resolve(flow(capped, name="p"))


def test_a_lambda_is_refused_as_a_step_and_as_a_condition_and_a_column_name_is_a_bool_condition():
    double = step(lambda x: x * 2, name="double")
    cap = writer(float, "cap").named("cap")
    assert problem(double) == ("p/double: a lambda declares no types; write it as a function, "
                               "`def name(x: float) -> float: ...`")
    assert "a lambda declares no types" in problem(branch(step(lambda n: 1, name="pick"), cap, cap.named("again"), modifies=["cap"], name="b"))
    plan = resolve(flow(branch("is_new", cap, modifies=["cap"], name="b"), name="p"))
    assert [i.annotation for i in plan.inputs if i.name == "is_new"] == [bool | None]


# ---- frame steps

def test_a_frame_step_says_what_it_reads_and_the_type_of_each_column_it_writes():
    for declared in ({}, {"reads": ["a"]}, {"writes": {"b": float}}, {"reads": ["a"], "writes": ["b"]}):
        with pytest.raises(WiringError, match=r"frame step join: declare the columns it reads, and the type of each column"):
            frame_step(lambda df: df, name="join", **declared)


def test_a_column_only_an_untyped_frame_step_reads_is_refused_and_one_another_step_types_is_not():
    join = frame_step(lambda df: df, name="join", reads=["v"], writes={"b": float})
    assert problem(join) == ("p/join: no step says what type the input column 'v' has; write its type, for example "
                             "`reads={'v': str}`")
    for steps in ((join, reader(str)), (reader(str), join), (writer(str), join)):
        resolve(flow(*steps, name="p"))
    plan = resolve(flow(join, reader(str), name="p"))
    assert [(i.name, i.annotation) for i in plan.inputs] == [("v", str)]


@pytest.mark.parametrize("dtype, read", [(pl.Int32, int), (pl.Float32(), float), (pl.Boolean, bool), (pl.String, str),
                                         (pl.List(pl.Float64), list[float]), (pl.List(pl.Struct({"price": pl.Float64})), list[Item]),
                                         (pl.Date, dt.date), (pl.Datetime("us"), dt.datetime), (pl.Enum(["a"]), str)], ids=str)
def test_a_polars_dtype_is_the_python_type_of_its_values(dtype, read):
    load = frame_step(lambda df: df, name="load", reads=[], writes={"v": dtype})
    resolve(flow(load, reader(read), name="p"))
    assert "p/read reads 'v' as set, but p/load writes it as" in problem(load, reader(set))


@pytest.mark.parametrize("dtype, like", [(pl.Decimal(38, 4), "Decimal[18, 4]"), (pl.Null, "float"), (pl.Object, "float")])
def test_a_polars_dtype_that_does_not_say_one_type_is_refused(dtype, like):
    load = frame_step(lambda df: df, name="load", reads=[], writes={"v": dtype})
    assert problem(load).endswith(f"which is not one type; write its type, for example `writes={{'v': {like}}}`")


# ---- a read and its writer

SAME = [(float, float), (int, float), (int | None, float | None), (list[int], list[float]), (list, list[float]), (list[Item], list),
        (str, Text), (str, bytes), (Text, str), (Literal["a", "b"], str), (Literal["a"], Text), (str, Literal["a"]),
        (Item, dict), (Struct[Item], dict), (Struct[Item], Item), (list[Item], Columnar[Item]), (Columnar[Item], list[dict]),
        (Currency, Currency | None), (Decimal[18, 2], Decimal[10, 2]), (Rate, float), (int, Score), (int, MaybeRate)]
OTHER = [(float, int), (int, bool), (bool, int), (bool, float), (int, str), (str, float), (list[float], list[int]), (float, list[float]),
         (dict, list), (dt.datetime, dt.date), (Currency, float), (int, Currency), (Currency, Decimal[18, 2]),
         (Decimal[18, 4], Decimal[18, 2]), (Rate, Score), (Literal[1, 2], str)]


@pytest.mark.parametrize("wrote, read", SAME, ids=str)
def test_a_read_at_its_writers_type_an_int_as_a_float_and_one_string_type_as_another_build(wrote, read):
    resolve(flow(writer(wrote), reader(read), name="p"))


def test_a_sequence_may_be_read_as_a_sequence_of_other_items():
    resolve(flow(writer(Sequence[int]), reader(Sequence[float]), name="p"))
    resolve(flow(reader(Sequence[int], label="a"), reader(Sequence[float], label="b"), name="p"))


@pytest.mark.parametrize("wrote, read", OTHER, ids=str)
def test_a_read_at_another_type_is_refused(wrote, read):
    assert problem(writer(wrote), reader(read)).startswith("p/read reads 'v' as ")


def test_the_message_names_both_steps_and_both_types_and_a_literal_as_the_type_of_its_choices():
    assert problem(writer(float), reader(int)) == (
        "p/read reads 'v' as int, but p/write_v writes it as float. Annotate both the same, and convert in the step "
        "that needs the other.")
    assert "but p/write_v writes it as str. " in problem(writer(Literal["a", "b"]), reader(float))
    assert "as Decimal[18, 2], but p/write_v writes it as Currency. " in problem(writer(Currency), reader(Decimal[18, 2]))


@pytest.mark.parametrize("one, two", [(int, float), (float, str), (list[Item], list[Other]), (list[Item], list[dict]), (Item, dict),
                                      (Currency, Decimal[18, 2])], ids=str)
def test_every_reader_of_an_input_column_reads_one_type(one, two):
    message = problem(reader(one, label="a"), reader(two, label="b"))
    assert message.startswith("p/a reads input column 'v' as ") and "; an input column has one type. " in message


@pytest.mark.parametrize("one, two", [(str, Text), (Text, bytes), (str, Literal["a"]), (float | None, float), (int, Score)], ids=str)
def test_readers_of_an_input_column_may_read_one_type_in_their_own_way(one, two):
    plan = resolve(flow(reader(one, label="a"), reader(two, label="b"), name="p"))
    (column,) = plan.inputs
    assert column.annotation == resolve(reader(one)).inputs[0].annotation


# ---- branches, loops, each, relabels

def pick(kind: int) -> int:
    return kind


# Each row is one type in every way it may be written; two rows are never one type.
ONE_TYPE = [
    (float, Rate, MaybeRate, np.float32), (int, Score, Literal[1, 2], np.int32 | None), (bool, pl.Boolean),
    (str, str | None, Text, Text | None, Literal["a", "b"], pl.String), (bytes, bytes | None, pl.Binary, pl.Binary()),
    (dt.date, pl.Date), (dt.datetime, pl.Datetime("us")), (pl.Datetime,), (pl.Datetime("ms"),), (pl.Datetime("us", "UTC"),),
    (dt.timedelta, pl.Duration("us")), (pl.Duration,), (pl.Duration("ms"),), (pl.Categorical, pl.Categorical()), (pl.Enum(["a"]),), (pl.Enum(["b"]),),
    (Currency, Currency["R"]), (Decimal[18, 2], Decimal[10, 2] | None), (Decimal[18, 4],),
    (Item, Goods, Item | None, Struct[Item]), (Other,), (Wide, Struct[Wide]), (Page[int],), (Page[float],),
    (dict,), (dict[str, Any],), (dict[str, int], dict[str, int | None]), (dict[str, float], dict[str, Rate]), (dict[str, dict],),
    (dict[str, dt.date],), (dict[str, dt.timedelta],), (dict[str, bytes],), (dict[str, str], dict[str, Literal["a"]]), (dict[Text, str],),
    (Mapping[str, list[int]],), (Mapping[str, list[float]],), (pl.Struct,), (pl.Struct({"price": pl.Int64}),), (pl.Struct({"price": pl.Float64}),),
    (list, list | None), (pl.List,), (list[dict],), (list[dict[str, int]],), (list[dict[str, str]],), (list[int], pl.List(pl.Int64)),
    (pl.List(pl.Int8), pl.List(pl.Int8())), (pl.Array(pl.Int64, 1), pl.Array(pl.Int64(), 1)), (pl.Array(pl.Int64, 2),), (list[float], pl.List(pl.Float64)),
    (list[str], pl.List(pl.String)), (list[bytes], pl.List(pl.Binary)), (list[Text],), (Rows[int],), (Rows[float],),
    (list[dt.datetime], pl.List(pl.Datetime("us"))), (pl.List(pl.Datetime("ms")),),
    (pl.Struct({"t": pl.Datetime}),), (pl.Struct({"t": pl.Datetime("us", "UTC")}),), (pl.Array(pl.Datetime, 1),), (pl.Array(pl.Datetime("us", "UTC"), 1),),
    (list[Item], list[Goods], list[Item] | None, Columnar[Item], list[Struct[Item]]), (list[Wide], Columnar[Wide]),
    (Sequence,), (Sequence[int],), (Sequence[float], Sequence[Rate | None]), (Sequence[str], Sequence[Literal["a"]]), (Sequence[bytes],),
    (Sequence[Text],), (Sequence[Item], Sequence[Goods | None]), (Sequence[Wide],), (Sequence[list[int]],), (Sequence[list[float]],),
    (Sequence[dict[str, int]],), (Sequence[dict[str, float]],), (list[Sequence[int]],), (list[Sequence[float]],),
    (Iterable[Item],), (Iterable[Wide],), (tuple[Item, ...],), (tuple[Wide, ...],), (tuple[float, ...], tuple[Rate, ...])]


def arms(one, two):
    return branch(pick, writer(one).named("a"), writer(two).named("b"), modifies=["v"], name="b")


@pytest.mark.parametrize("types", ONE_TYPE, ids=str)
def test_the_arms_of_a_branch_may_write_one_type_in_their_own_way_and_no_other(types):
    for t in types:
        resolve(flow(arms(types[0], t), arms(t, types[0]).named("c"), name="p"))
    for other in ONE_TYPE:
        if other is not types:
            for two in other:
                assert problem(arms(types[-1], two)).startswith("branch p/b: the arms disagree on the type of 'v': p/b/a writes ")


def test_a_value_an_arm_leaves_alone_and_an_input_column_have_the_arms_type():
    skip = writer(int, "note")
    kept = branch(pick, writer(float), skip, modifies=["v"], name="b")
    assert "p/write_v writes str" in problem(writer(str), kept)
    assert "p/b/write_v writes float, the input column writes str" in problem(
        branch(pick, writer(float), reader(str), modifies=["v"], name="b"))
    assert resolve(flow(kept, name="p")).outputs["v"].annotation is float


def bands():
    return DecisionTableConfig.load({
        "type": "decision_table", "name": "bands", "columns": {"band": "String", "code": "String"},
        "rows": [{"band": "a", "code": "t"}], "outputs": ["band"], "default": ["z"],
        "expression": {"type": "eq", "variable": "v", "value_column": "code"}})


def test_an_input_column_joins_only_the_type_its_first_reader_declares():
    note = writer(int, "note")
    # A table, like a tree, declares the text it reads as bytes, and nothing says which of the two the column holds.
    for reads, wrote, fits in ((reader(bytes), bytes, True), (reader(bytes), str, False), (reader(bytes | None), str, False),
                               (reader(Text), str, True), (reader(Text), bytes, False), (reader(str), Text, True),
                               (bands(), bytes, True), (bands(), str, False), (flow(reader(str), bands()), str, True)):
        keeps = flow(reads, note, name="keeps").emit("v")
        writes = flow(writer(wrote), note, name="writes").emit("v")
        for pair in ((keeps, writes), (writes, keeps)):
            merged = branch(pick, *pair, modifies=["note"], name="b")
            for pipeline in (merged, each("lines", merged, name="e")):
                if fits:
                    resolve(flow(pipeline, name="p"))
                else:
                    assert "disagree on the type of 'v': " in problem(pipeline)


@pytest.mark.parametrize("one, two, said", [
    (bytes, str, "p/b/a writes bytes, p/b/b writes str"),
    (Literal["a", "b"], bytes | None, "p/b/a writes str, p/b/b writes bytes | None"),
    (str, pl.Categorical, "p/b/a writes str, p/b/b writes Categorical"),
    (dt.datetime, pl.Datetime("us", "UTC"), "p/b/a writes datetime, p/b/b writes Datetime(time_unit='us', time_zone='UTC')")], ids=str)
def test_the_message_tells_the_two_types_apart(one, two, said):
    assert problem(arms(one, two)) == f"branch p/b: the arms disagree on the type of 'v': {said}"


def test_what_the_arms_emit_and_what_a_loop_starts_from_have_one_type():
    arms = [flow(writer(t), writer(int, "note"), name=n).emit("v") for t, n in ((float, "a"), (str, "b"))]
    assert "the arms disagree on the type of 'v'" in problem(branch(pick, *arms, modifies=["note"], name="b"))

    def more(v: float) -> bool:
        return v < 5.0

    again = loop(more, writer(float).named("again"), carries=["v"], max_iterations=3, name="l")
    resolve(flow(writer(float), again, name="p"))
    assert problem(writer(int), again) == ("loop p/l: the starting value and the body disagree on the type of 'v': "
                                           "p/write_v writes int, p/l/again writes float")


def test_a_record_kept_from_before_a_branch_or_a_loop_has_the_type_written_there():
    def more(x: float) -> bool:
        return x < 5.0

    kept = branch(pick, writer(Item).named("a"), writer(int, "note"), modifies=["v"], name="b")
    again = loop(more, writer(Item).named("a"), carries=["v"], max_iterations=3, name="l")
    for step_ in (kept, again):
        said = problem(writer(Wide), step_)
        assert "disagree on the type of 'v': " in said and "p/write_v writes Wide" in said and "/a writes Item" in said
        resolve(flow(writer(Item), step_, name="p"))


def test_an_input_column_a_carry_or_an_items_field_an_arm_emits_has_the_type_another_arm_writes():
    def more(v: float) -> bool:
        return v < 5.0

    note = writer(int, "note")
    keeps, reads, writes = (flow(*steps, name=n).emit("v") for n, steps in (
        ("keeps", [note]), ("reads", [reader(float), note]), ("writes", [writer(float), note])))
    for first in (keeps, reads):
        for arms in ((first, writes), (writes, first)):
            merged = branch(pick, *arms, modifies=["note"], name="b")
            again = loop(more, flow(merged, writer(float).named("last"), name="body"), carries=["v"], max_iterations=3, name="l")
            for pipeline in (merged, flow(writer(float), again, name="q"), each("lines", merged, name="e")):
                versions = resolve(flow(pipeline, name="p")).versions
                assert {v.annotation for v in versions if v.name == "v"} == {float}


def test_an_items_field_has_one_type_in_an_each_and_in_a_nested_one():
    a, b = reader(int, "qty", "a"), reader(float, "qty", "b")
    said = "reads item field 'qty' as int, but {}/b reads it as float; an item field has one type. "
    assert said.format("p/e") in problem(each("lines", flow(a, b, name="body"), name="e")).replace("/body", "")
    inner = each("parts", flow(a, b, name="body"), name="in")
    assert said.format("p/e/in") in problem(each("lines", inner, name="e")).replace("/body", "")
    join = frame_step(lambda df: df, name="join", reads=["qty"], writes={"b": float})
    assert "no step says what type the item field 'qty' has" in problem(each("lines", join, name="e"))


def test_an_each_reads_a_list_of_records():
    read_qty = reader(int, "qty")
    for wrote in (list, list[dict], list[Item], Columnar[Item]):
        resolve(flow(writer(wrote, "lines"), each("lines", read_qty, name="e"), name="p"))
    for wrote in (list[float], float, dict):
        assert problem(writer(wrote, "lines"), each("lines", read_qty, name="e")).startswith("p/e reads 'lines' as list[dict], but ")


def test_a_relabelled_name_is_checked_under_the_name_it_reads_and_writes():
    assert "p/read reads 'w' as int, but p/write_v writes it as float" in problem(writer(float).relabel(writes={"v": "w"}), reader(int, "w"))


def test_a_tree_reads_its_features_at_the_type_a_step_writes():
    table = DecisionTableConfig.load({
        "type": "decision_table", "name": "bands", "columns": {"band": "String"},
        "rows": [{"band": "a"}], "outputs": ["band"], "default": ["z"],
        "expression": {"type": "is_true", "variable": "new"}})
    resolve(flow(writer(bool, "new"), table, reader(str, "band"), name="p"))
    assert problem(writer(int, "new"), table) == (
        "p/bands reads 'new' as bool | None, but p/write_new writes it as int. Declare `bool` in p/write_new, "
        "or add a step before p/bands that converts it.")
    assert "p/read reads 'band' as float, but p/bands writes it as str" in problem(writer(bool, "new"), table, reader(float, "band"))


# ---- one check, whatever way in

def ratio(debt, income: float) -> float:
    return debt / income


def typed_ratio(debt: float, income: float) -> float:
    return debt / income


UNTYPED = flow(ratio, name="p")
FRAME = pl.DataFrame({"debt": [1.0], "income": [4.0]})


def edit(tmp_path):
    flow(step(typed_ratio, name="ratio", output="ratio"), name="p").session(FRAME).replace("p/ratio", ratio)


def stage(tmp_path):
    store = JsonFileStore(basepath=str(tmp_path))
    store.create_version({"params": {}})
    RequestHandler(store, UNTYPED).stage()


WAYS = {**{f"compile {e}": lambda tmp_path, e=e: UNTYPED.compile(e) for e in ENGINES},
        "run a frame": lambda tmp_path: UNTYPED.run(FRAME), "run a lazy frame": lambda tmp_path: UNTYPED.run(FRAME.lazy()),
        "run a record": lambda tmp_path: UNTYPED.run({"debt": 1.0, "income": 4.0}),
        "a session": lambda tmp_path: UNTYPED.session(FRAME), "a debug edit": edit, "serving": stage,
        "describe": lambda tmp_path: describe(UNTYPED), "the checks": lambda tmp_path: checks.run(UNTYPED)}


@pytest.mark.parametrize("way", WAYS)
def test_every_way_in_refuses_an_untyped_pipeline_with_one_message(way, tmp_path):
    with pytest.raises(WiringError) as error:
        WAYS[way](tmp_path)
    assert str(error.value) == "p/ratio: argument 'debt' has no type; write its type, for example `debt: float`"
