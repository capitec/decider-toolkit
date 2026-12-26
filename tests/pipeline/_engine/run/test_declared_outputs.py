"""A step's dict, TypedDict and list outputs are held to the type it declares, in every mode."""
from __future__ import annotations

import datetime as dt
import io
import json
import math
import warnings
from typing import Annotated, NotRequired, TypedDict

import numpy as np
import polars as pl
import pytest
import typing_extensions
from pydantic import Field

from decikit.pipeline._engine.run import Engine, FusedEngine
from decikit.pipeline.steps import allow_fallback, flow, step
from decikit.pipeline.config import JsonFileStore
from decikit.exceptions import FallbackWarning
from decikit.types import Columnar, Struct, Text
from decikit._tooling.serving import RequestHandler

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")  # dict outputs run in Python

MODES = ("interpreted", "stepped", "fused")


class Offer(TypedDict):
    v: float


class Tagged(TypedDict):
    v: float
    note: NotRequired[str]


class Pair(TypedDict):
    lo: float
    hi: float


def bound(fn, mode):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FallbackWarning)
        return Engine.resolve(mode)().bind(flow(fn, name="p"))


def labelled(x: float) -> Offer:
    return {"v": "high" if x > 1 else x}


def constant_text(x: float) -> Offer:
    return {"v": "high"}


def one_bad_in_list(x: float) -> list[Offer]:
    return [{"v": 1.0}, {"v": "high"}]


def widened(x: float) -> Offer:
    return {"v": 3}


def bool_for_float(x: float) -> Offer:
    return {"v": True}


def optional_note(x: float) -> Tagged:
    return {"v": x}


@allow_fallback
def declared_fallback(x: float) -> Offer:
    return {"v": "high"}


def pair(x: float) -> Struct[Pair]:
    return {"lo": x, "hi": "up"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fn", [constant_text, one_bad_in_list, declared_fallback])
def test_a_wrong_value_in_a_declared_dict_output_is_refused_naming_step_and_field(mode, fn):
    exe = bound(fn, mode)
    with pytest.raises(ValueError, match=rf"step p/{fn.__name__}: output '{fn.__name__}' row 0.*v.*'high'"):
        exe.run({"x": 1.0})


@pytest.mark.parametrize("mode", MODES)
def test_a_frame_run_refuses_a_wrong_value_instead_of_turning_numbers_into_text(mode):
    exe = bound(labelled, mode)
    with pytest.raises(ValueError, match=r"step p/labelled: output 'labelled' row 1, field v.*'high'"):
        exe.run(pl.DataFrame({"x": [0.5, 2.0]}))


class Item(TypedDict):
    price: float
    count: int


def tuple_struct(x: float) -> Struct[Item]:
    return (x, x)


def good_struct(x: float) -> Struct[Item]:
    return (x, 1)


def tuple_rows(x: float) -> Columnar[Item]:
    return [(x, 1), (x, 2.5)]


def good_rows(x: float) -> Columnar[Item]:
    return [(x, 1), (x + 1, 2)]


def short_tuple_rows(x: float) -> Columnar[Item]:
    return [(x,)]


@pytest.mark.parametrize("fn, field", [(tuple_struct, "count"), (tuple_rows, "count"), (short_tuple_rows, "")])
def test_a_tuple_output_that_cannot_be_the_declared_record_is_reported_at_compile_time(fn, field):
    exe = FusedEngine().bind(flow(fn, name="p"))
    with pytest.warns(FallbackWarning, match=f"p/{fn.__name__} runs in Python"):
        with pytest.raises(ValueError, match=f"step p/{fn.__name__}: output '{fn.__name__}' row 0"):
            exe.run({"x": 1.0})
    assert fn.__name__ in " ".join(exe.fallbacks())
    if field:
        assert f"field '{field}'" in exe.fallbacks()[f"p/{fn.__name__}"]


@pytest.mark.parametrize("fn", [good_struct, good_rows])
def test_a_tuple_output_matching_the_declared_record_stays_in_the_kernel(fn):
    exe = FusedEngine(strict_compile=True).bind(flow(fn, name="p"))
    assert exe.run({"x": 1.0})[fn.__name__] is not None
    assert exe.fallbacks() == {}


@pytest.mark.parametrize("mode", MODES)
def test_an_int_is_a_valid_float_but_a_bool_is_not(mode):
    assert bound(widened, mode).run({"x": 1.0})["widened"] == {"v": 3}
    with pytest.raises(ValueError, match="bool_for_float.*field v"):
        bound(bool_for_float, mode).run({"x": 1.0})


@pytest.mark.parametrize("mode", MODES)
def test_a_missing_not_required_key_is_accepted(mode):
    assert bound(optional_note, mode).run({"x": 1.0})["optional_note"] == {"v": 1.0}


class Scored(TypedDict):
    score: Annotated[float, Field(gt=0)]
    note: NotRequired[str]


def scored(x: float) -> Scored:
    return {"score": x}


def test_a_typeddict_output_is_held_to_its_field_constraints():
    exe = bound(scored, "interpreted")
    assert exe.run({"x": 1.0})["scored"] == {"score": 1.0}
    with pytest.raises(ValueError, match=r"step p/scored: output 'scored' row 0, field score"):
        exe.run({"x": -1.0})


def test_a_struct_output_is_held_to_its_fields():
    with pytest.raises(ValueError, match="output 'pair' row 0, field hi"):
        bound(pair, "interpreted").run({"x": 1.0})


def mixed_rows(x: float) -> list[Offer]:
    return [{"v": int(x)}] if x < 2 else [{"v": x}]


@pytest.mark.parametrize("mode", MODES)
def test_a_typed_list_with_an_int_in_one_row_and_a_float_in_the_next_keeps_the_float(mode):
    out = bound(mixed_rows, mode).run(pl.DataFrame({"x": [1.0, 2.5]}))
    assert out["mixed_rows"].to_list() == [[{"v": 1.0}], [{"v": 2.5}]]


def untyped(x: float) -> dict:
    return {"v": "high" if x > 1 else x}


def untyped_numbers(x: float) -> dict:
    return {"v": int(x) if x > 1 else x}


def int_keys(x: float) -> dict:
    return {1: x}


@allow_fallback
def int_keys_in_list(x: float) -> list[dict]:
    return [{1: x}]


@pytest.mark.parametrize("mode", MODES)
def test_an_undeclared_dict_with_a_number_in_one_row_and_text_in_the_next_is_refused(mode):
    with pytest.raises(ValueError, match="output 'untyped', field v.*number and str"):
        bound(untyped, mode).run(pl.DataFrame({"x": [0.5, 2.0]}))


@pytest.mark.parametrize("mode", MODES)
def test_an_undeclared_dict_widens_an_int_beside_a_float(mode):
    out = bound(untyped_numbers, mode).run(pl.DataFrame({"x": [0.5, 2.0]}))
    assert out["untyped_numbers"].to_list() == [{"v": 0.5}, {"v": 2.0}]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fn, key", [(int_keys, "int_keys"), (int_keys_in_list, "int_keys_in_list")])
def test_a_frame_run_turns_non_string_dict_keys_into_text_and_a_record_run_keeps_them(mode, fn, key):
    exe = bound(fn, mode)
    out = exe.run(pl.DataFrame({"x": [0.5]}))[key].to_list()[0]
    assert out in ({"1": 0.5}, [{"1": 0.5}])
    assert exe.run({"x": 0.5})[key] in ({1: 0.5}, [{1: 0.5}])


class Count(TypedDict):
    n: int
    share: float
    flag: bool


def numpy_numbers(x: float) -> list[Count]:
    return [{"n": np.int64(3), "share": np.float32(0.5), "flag": np.bool_(x > 1)}]


@pytest.mark.parametrize("mode", MODES)
def test_a_numpy_number_in_a_declared_dict_is_the_number_it_is(mode):
    exe = bound(numpy_numbers, mode)
    assert exe.run({"x": 2.0})["numpy_numbers"] == [{"n": 3, "share": 0.5, "flag": True}]
    assert exe.run(pl.DataFrame({"x": [0.5, 2.0]}))["numpy_numbers"].to_list() == [
        [{"n": 3, "share": 0.5, "flag": False}], [{"n": 3, "share": 0.5, "flag": True}]]


def test_a_numpy_number_in_a_dict_output_is_served_as_json(tmp_path):
    store = JsonFileStore(basepath=str(tmp_path / "configs"))
    store.create_version({"params": {}})
    handler = RequestHandler(store, lambda: flow(numpy_numbers, name="p"))
    handler.stage()
    handler.activate()
    body = handler.process_fn(b'{"x": 2.0}', "application/json", "application/json").content
    assert json.loads(body)["numpy_numbers"] == [{"n": 3, "share": 0.5, "flag": True}]


def counted(x: float) -> list[Count]:
    return [{"n": 1, "share": 0.5, "flag": True}, {"n": x, "share": 0.5, "flag": True}]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("x", [7.5, 7.0, math.nan])
def test_a_float_in_an_int_field_of_a_declared_list_is_refused_naming_the_field(mode, x):
    with pytest.raises(ValueError, match=r"output 'counted' row 0, field 1\.n: .*valid integer"):
        bound(counted, mode).run({"x": x})


def numpy_in_one_row(x: float) -> dict:
    return {"n": np.int64(3) if x > 1 else 4}


@pytest.mark.parametrize("mode", MODES)
def test_an_undeclared_dict_counts_a_numpy_number_as_a_number(mode):
    assert bound(numpy_in_one_row, mode).run(pl.DataFrame({"x": [0.5, 2.0]}))["numpy_in_one_row"].to_list() == [
        {"n": 4}, {"n": 3}]


class Line(TypedDict):
    amount: float
    fee: float | None


class Plan(TypedDict):
    lines: list[Line]
    total: Offer


def whole_numbers(x: float) -> Plan:
    return {"lines": [{"amount": 6, "fee": 2}, {"amount": 1.5, "fee": None}], "total": {"v": 3}}


def plans(x: float) -> list[Plan]:
    return [{"lines": [{"amount": 6, "fee": 2}, {"amount": 1.5, "fee": None}], "total": {"v": 3}}]


FLOATS = {"lines": [{"amount": 6.0, "fee": 2.0}, {"amount": 1.5, "fee": None}], "total": {"v": 3.0}}


@pytest.mark.parametrize("mode", (*MODES, "polars"))
@pytest.mark.parametrize("fn, row", [(whole_numbers, FLOATS), (plans, [FLOATS])])
def test_an_int_in_a_nested_float_field_is_a_float_in_the_frame(mode, fn, row):
    exe = bound(fn, mode)
    frame = pl.DataFrame({"x": [1.0, 2.0]})
    out = exe.run(frame.lazy()).collect() if mode == "polars" else exe.run(frame)
    assert out[fn.__name__].to_list() == [row, row]
    if mode != "polars":
        assert exe.run({"x": 1.0})[fn.__name__] == fn(1.0)


class ExtLine(typing_extensions.TypedDict):
    amount: float


def ext_lines(x: float) -> list[ExtLine]:
    return [{"amount": 6}]


@pytest.mark.parametrize("mode", MODES)
def test_a_typing_extensions_typeddict_list_output_keeps_its_declared_float(mode):
    out = bound(ext_lines, mode).run(pl.DataFrame({"x": [1.0]}))
    assert out.schema["ext_lines"] == pl.List(pl.Struct({"amount": pl.Float64}))


class Folder(TypedDict):
    size: float
    inside: list[Folder]


def folder(x: float) -> Folder:
    return {"size": x, "inside": [{"size": 1.0, "inside": []}]}


def wrong_folder(x: float) -> Folder:
    return {"size": "big", "inside": []}


@pytest.mark.parametrize("mode", MODES)
def test_a_typeddict_that_holds_itself_is_an_output_checked_against_its_fields(mode):
    assert bound(folder, mode).run({"x": 2.0})["folder"] == folder(2.0)
    assert bound(folder, mode).run(pl.DataFrame({"x": [2.0]}))["folder"].to_list() == [folder(2.0)]
    with pytest.raises(ValueError, match="field size"):
        bound(wrong_folder, mode).run({"x": 2.0})


def folder_size(folder: Folder) -> float:
    return folder["size"] + sum(f["size"] for f in folder["inside"])


@pytest.mark.parametrize("mode", (*MODES, "polars"))
def test_a_typeddict_that_holds_itself_is_an_input_of_a_frame_run(mode):
    assert bound(folder_size, mode).run(pl.DataFrame({"folder": [folder(2.0)]}))["folder_size"].to_list() == [3.0]


def test_a_typeddict_that_holds_itself_is_an_input_a_handler_serves(tmp_path):
    store = JsonFileStore(basepath=str(tmp_path / "configs"))
    store.create_version({"params": {}})
    handler = RequestHandler(store, lambda: flow(folder_size, name="p"))
    handler.stage()
    handler.activate()
    body = handler.process_fn(json.dumps({"folder": folder(2.0)}).encode(), "application/json", "application/json")
    assert json.loads(body.content)["folder_size"] == 3.0


class Flagged(TypedDict):
    amount: float
    ok: bool


class Flags(TypedDict):
    lines: list[Flagged]


def numpy_fields(x: float) -> Flags:
    return {"lines": [{"amount": np.int64(6), "ok": np.bool_(True)}, {"amount": 1.5, "ok": False}]}


@pytest.mark.parametrize("mode", MODES)
def test_a_numpy_number_in_a_nested_field_is_its_python_value_in_the_frame(mode):
    out = bound(numpy_fields, mode).run(pl.DataFrame({"x": [1.0]}))["numpy_fields"]
    assert out.to_list() == [{"lines": [{"amount": 6.0, "ok": True}, {"amount": 1.5, "ok": False}]}]
    assert out.dtype == pl.Struct({"lines": pl.List(pl.Struct({"amount": pl.Float64, "ok": pl.Boolean}))})


def later(ts: dt.datetime) -> dt.datetime:
    return ts + dt.timedelta(hours=1)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("zone", ["UTC", "Africa/Johannesburg"])
def test_a_datetime_output_in_the_zone_of_a_typed_input_column_stays_typed_in_it(mode, zone):
    frame = pl.DataFrame({"ts": [dt.datetime(2026, 1, 15, 8), dt.datetime(2026, 7, 15, 8)]}).with_columns(
        pl.col("ts").dt.replace_time_zone(zone))
    out = bound(later, mode).run(frame)
    assert out.schema["later"] == pl.Datetime("us", zone)
    assert out["later"].to_list() == [v + dt.timedelta(hours=1) for v in frame["ts"].to_list()]
    out.write_parquet(io.BytesIO())


@step(outputs=("score", "limit"))
def too_few_by_name(name: str, x: float) -> tuple[float, float]:
    return (x,)


@step(outputs=("score", "limit"))
def too_few(x: float) -> tuple[float, float]:
    return (x,)


@step(outputs=("score", "limit"))
def too_many(x: float) -> tuple[float, float]:
    return (x, x, x)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fn, count", [(too_few_by_name, 1), (too_few, 1), (too_many, 3)])
def test_a_step_returning_more_or_fewer_values_than_its_outputs_is_refused(mode, fn, count):
    exe = bound(fn, mode)
    for data in (pl.DataFrame({"name": ["a", "b"], "x": [1.5, 2.5]}), {"name": "a", "x": 1.5}):
        with pytest.raises(ValueError, match=f"p/{fn.name}: returned {count} values per row, but declares 2 outputs"):
            exe.run(data)


class Quote(TypedDict):
    term: int
    rate: float


@step(outputs=("offer", "score"))
def quote(months: float) -> tuple[Struct[Quote], float]:
    return (months * 1.5, 0.1), months


@step(outputs=("offer", "score"))
def quote_dict(months: float) -> tuple[Struct[Quote], float]:
    return {"term": 1, "rate": months}, months


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("months", [21.6, math.nan])
def test_a_float_for_an_int_field_of_a_struct_beside_other_outputs_is_refused(mode, months):
    exe = bound(quote, mode)
    for data in (pl.DataFrame({"months": [months]}), {"months": months}):
        with pytest.raises(ValueError, match="step p/quote: output 'offer' row 0, field term"):
            exe.run(data)


@pytest.mark.parametrize("mode", MODES)
def test_a_dict_for_a_struct_beside_other_outputs_runs_in_python(mode):
    exe = bound(quote_dict, mode)
    assert exe.run({"months": 2.5})["offer"] == {"term": 1, "rate": 2.5}
    assert exe.run(pl.DataFrame({"months": [2.5]}))["offer"].to_list() == [{"term": 1, "rate": 2.5}]


class Named(TypedDict):
    name: str


def in_a_dict(s: Text) -> dict[str, str]:
    return {"name": s}


def in_records(s: Text) -> list[Named]:
    return [{"name": s}]


def in_a_list(s: Text) -> list[str]:
    return [s]


@pytest.mark.parametrize("engine", MODES)
@pytest.mark.parametrize("fn, want", [(in_a_dict, {"name": "ab"}), (in_records, [{"name": "ab"}]), (in_a_list, ["ab"])])
def test_text_a_step_puts_inside_its_output_is_a_str_to_the_caller(engine, fn, want):
    exe = flow(allow_fallback(fn), name="p").compile(engine)
    got = exe.run({"s": "ab"})[fn.__name__]
    assert got == want and "Text" not in repr(got)
    assert exe.run(pl.DataFrame({"s": ["ab"]}))[fn.__name__].to_list() == [want]
