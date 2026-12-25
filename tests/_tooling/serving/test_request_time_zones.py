"""A time zone sent in a request reaches the step the same from a record and from an array."""
import datetime as dt
import io
import json

import polars as pl
import pytest
from typing import Any
from typing_extensions import TypedDict

from decikit._tooling.serving import RequestHandler
from decikit.exceptions import DecikitError
from decikit.pipeline.config import JsonFileStore
from decikit.pipeline.steps import flow, frame_step

pytestmark = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")

NAIVE, Z, P2, M530 = ("2026-01-15T10:00:00", "2026-01-15T10:00:00Z", "2026-01-15T10:00:00+02:00",
                      "2026-01-15T10:00:00-05:30")
AWARE = [Z, P2, M530, "2026-01-15T10:00:00.5+02:00", "2026-01-15 10:00:00-05:30"]
ENGINES = ["interpreted", "stepped", "fused"]


def clock(ts: dt.datetime) -> str:
    return f"{ts.hour}|{ts.utcoffset()}"


def clock_if_any(ts: dt.datetime | None) -> str:
    return "none" if ts is None else clock(ts)


def hour(ts: dt.datetime) -> int:
    return ts.hour


def shift(ts: dt.datetime) -> dt.datetime:
    return ts + dt.timedelta(hours=1)


def flip(x: float) -> dt.datetime:
    return dt.datetime(2026, 1, 15, tzinfo=dt.timezone.utc) if x > 0 else dt.datetime(2026, 1, 15)


class Event(TypedDict):
    at: dt.datetime


def event_clocks(events: list[Event]) -> str:
    return ",".join(clock(e["at"]) for e in events)


def stamps(ts: list[dt.datetime]) -> str:
    return ",".join(clock(t) for t in ts)


def shifts(ts: dt.datetime) -> list[dt.datetime]:
    return [ts, ts + dt.timedelta(hours=1)]


def as_event(ts: dt.datetime) -> Event:
    return {"at": ts}


def as_dict(ts: dt.datetime) -> dict:
    return {"at": ts, "n": 1}


def as_any(ts: dt.datetime) -> Any:
    return ts


def mixed_list(ts: dt.datetime) -> list[dt.datetime]:
    return [ts, ts.replace(tzinfo=None)]


@frame_step(reads={"x": float}, writes={"y": float})
def double(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(y=pl.col("x") * 2)


@frame_step(reads={"ts": dt.datetime}, writes={"hour_of": int})
def hour_of_frame(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(hour_of=pl.col("ts").dt.hour())


@frame_step(reads={"events": list[Event]}, writes={"n": int})
def count_events(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(n=pl.col("events").list.len())


def _handler(tmp_path, *steps, engine="fused", sample=None):
    store = JsonFileStore(basepath=str(tmp_path / "configs"))
    store.create_version({"params": {}})
    if sample is not None:
        (tmp_path / "sample.json").write_text(json.dumps(sample))
    handler = RequestHandler(store, lambda: flow(*steps, name="f"), engine=engine,
                             sample_request=None if sample is None else str(tmp_path / "sample.json"))
    handler.stage()
    handler.activate()
    return handler


def _post(handler, body, accept="application/json", content_type="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    return handler.process_fn(data, accept, content_type).content


def _send(handler, body):
    return json.loads(_post(handler, body))


@pytest.mark.parametrize("engine", ENGINES)
def test_an_array_hands_a_step_the_datetime_a_record_gets(tmp_path, engine):
    handler = _handler(tmp_path, clock, engine=engine)
    for stamp in [NAIVE, *AWARE]:
        record = _send(handler, {"ts": stamp})["clock"]
        assert [r["clock"] for r in _send(handler, [{"ts": stamp}] * 2)] == [record] * 2
    assert _send(handler, {"ts": P2})["clock"] == "10|2:00:00"


@pytest.mark.parametrize("engine", ENGINES)
def test_every_row_of_an_array_keeps_the_offset_it_was_sent_with(tmp_path, engine):
    handler = _handler(tmp_path, clock_if_any, engine=engine)
    rows = [{"ts": s} for s in AWARE] + [{"ts": None}, {"ts": P2}]
    answers = [_send(handler, r)["clock_if_any"] for r in rows]
    assert [r["clock_if_any"] for r in _send(handler, rows)] == answers
    assert len(set(answers)) == 4


@pytest.mark.parametrize("content_type, body", [
    ("application/jsonl", "\n".join(json.dumps({"ts": s}) for s in AWARE[:3])),
    ("text/csv", "ts\n" + "\n".join(AWARE[:3])),
])
def test_other_text_formats_keep_the_offset_too(tmp_path, content_type, body):
    handler = _handler(tmp_path, clock)
    want = [_send(handler, {"ts": s})["clock"] for s in AWARE[:3]]
    assert [r["clock"] for r in json.loads(_post(handler, body.encode(), content_type=content_type))] == want


def test_datetimes_inside_an_array_item_keep_their_offsets(tmp_path):
    handler = _handler(tmp_path, event_clocks)
    items = [{"events": [{"at": s} for s in AWARE[:3]]}, {"events": [{"at": P2}]}]
    want = [_send(handler, item)["event_clocks"] for item in items]
    assert [r["event_clocks"] for r in _send(handler, items)] == want
    assert want[1] == "10|2:00:00"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("step", [clock, event_clocks], ids=["top level", "nested"])
def test_a_pipeline_with_a_frame_step_gives_an_array_the_utc_a_record_gets(tmp_path, engine, step):
    nested = step is event_clocks
    sample = {"x": 1.0, "events": [{"at": NAIVE}]} if nested else {"x": 1.0, "ts": NAIVE}
    handler = _handler(tmp_path, double, step, engine=engine, sample=sample)
    row = {"x": 1.0, "events": [{"at": P2}, {"at": M530}]} if nested else {"x": 1.0, "ts": P2}
    record = _send(handler, row)[step.__name__]
    assert [r[step.__name__] for r in _send(handler, [row, row])] == [record] * 2
    assert record.startswith("8|0:00:00")


@pytest.mark.parametrize("engine", ENGINES)
def test_a_frame_step_reads_the_zone_aware_column_of_an_array(tmp_path, engine):
    handler = _handler(tmp_path, hour_of_frame, engine=engine, sample={"ts": Z})
    assert _send(handler, {"ts": P2})["hour_of"] == 8
    assert [r["hour_of"] for r in _send(handler, [{"ts": P2}, {"ts": M530}])] == [8, 15]


def test_a_frame_step_reads_the_zone_aware_items_of_an_array(tmp_path):
    handler = _handler(tmp_path, count_events, sample={"events": [{"at": Z}]})
    assert [r["n"] for r in _send(handler, [{"events": [{"at": P2}]}, {"events": [{"at": Z}, {"at": M530}]}])] == [1, 2]


@pytest.mark.parametrize("steps, sample", [
    ((clock,), {"ts": NAIVE}), ((double, clock), {"x": 1.0, "ts": NAIVE}), ((event_clocks,), {"events": [{"at": NAIVE}]}),
    ((double, event_clocks), {"x": 1.0, "events": [{"at": NAIVE}]}),
], ids=["row steps", "with a frame step", "nested", "nested with a frame step"])
@pytest.mark.parametrize("content_type, body", [
    ("application/json", lambda col: json.dumps(col).encode()),
    ("application/jsonl", lambda col: "\n".join(map(json.dumps, col)).encode()),
])
def test_an_array_mixing_timestamps_with_and_without_a_zone_is_a_400_on_every_path(tmp_path, steps, sample,
                                                                                   content_type, body):
    handler = _handler(tmp_path, *steps, sample=sample)
    nested = "events" in sample
    rows = [{**sample, "events": [{"at": s}]} if nested else {**sample, "ts": s} for s in (NAIVE, P2)]
    with pytest.raises(DecikitError, match="time zone"):
        _post(handler, body(rows), content_type=content_type)
    if nested:
        within = {**sample, "events": [{"at": NAIVE}, {"at": P2}]}
        with pytest.raises(DecikitError, match="time zone"):
            _post(handler, [within, within])


def test_a_csv_mixing_timestamps_with_and_without_a_zone_is_a_400(tmp_path):
    handler = _handler(tmp_path, clock)
    with pytest.raises(DecikitError, match="time zone"):
        _post(handler, f"ts\n{NAIVE}\n{P2}\n".encode(), content_type="text/csv")


def test_the_same_zone_mix_is_accepted_only_per_record(tmp_path):
    handler = _handler(tmp_path, clock)
    assert _send(handler, {"ts": NAIVE})["clock"] == "10|None"
    assert _send(handler, {"ts": P2})["clock"] == "10|2:00:00"


def _moment(text):
    value = dt.datetime.fromisoformat(text)
    return value, value.utcoffset()


@pytest.mark.parametrize("pipeline", [(shift,), (double, shift)], ids=["row steps", "with a frame step"])
def test_a_datetime_output_of_an_array_is_the_one_a_record_gets(tmp_path, pipeline):
    handler = _handler(tmp_path, *pipeline, sample={"x": 1.0, "ts": NAIVE})
    for stamp in (NAIVE, Z, P2, M530):
        record = _send(handler, {"x": 1.0, "ts": stamp})["shift"]
        assert [_moment(r["shift"]) for r in _send(handler, [{"x": 1.0, "ts": stamp}] * 2)] == [_moment(record)] * 2


def test_each_row_of_an_array_keeps_the_offset_of_the_datetime_a_step_returns(tmp_path):
    handler = _handler(tmp_path, shift)
    rows = [{"ts": P2}, {"ts": M530}, {"ts": Z}]
    assert [r["shift"] for r in _send(handler, rows)] == [_send(handler, r)["shift"] for r in rows]


def test_a_step_returning_naive_and_aware_datetimes_in_one_batch_is_an_error(tmp_path):
    handler = _handler(tmp_path, flip)
    assert _send(handler, {"x": 1.0})["flip"].startswith("2026-01-15T00:00:00")
    with pytest.raises(DecikitError, match="time zone"):
        _send(handler, [{"x": 1.0}, {"x": 0.0}])


@pytest.mark.parametrize("accept", ["application/json", "application/jsonl", "text/csv", "application/x-parquet",
                                    "application/vnd.apache.arrow.stream"])
def test_an_array_with_offsets_can_be_answered_in_every_format(tmp_path, accept):
    handler = _handler(tmp_path, clock)
    assert _post(handler, [{"ts": P2}, {"ts": M530}], accept)


def test_an_echoed_zone_aware_input_is_iso_text_in_every_format(tmp_path):
    handler = _handler(tmp_path, clock)
    rows = [{"ts": P2}, {"ts": M530}]
    assert [r["ts"] for r in _send(handler, rows)] == [P2, M530]
    assert _send(handler, {"ts": P2})["ts"] == P2
    for accept, read in [("application/vnd.apache.arrow.stream", pl.read_ipc_stream), ("application/x-parquet", pl.read_parquet)]:
        frame = read(io.BytesIO(_post(handler, rows, accept)))
        assert frame.schema["ts"] == pl.String and frame["ts"].to_list() == [P2, M530]
    assert [r["ts"] for r in map(json.loads, _post(handler, rows, "application/jsonl").decode().splitlines())] == [P2, M530]
    assert _post(handler, rows, "text/csv").decode().splitlines()[1].startswith(P2)


NESTED = [(event_clocks, "events", {"events": [{"at": NAIVE}]}, lambda s: [{"at": x} for x in s]),
          (stamps, "ts", {"ts": [NAIVE]}, list)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("frame", [False, True], ids=["row steps", "with a frame step"])
@pytest.mark.parametrize("step, name, sample, make", NESTED, ids=["list of structs", "list of datetimes"])
def test_a_record_mixing_timestamps_with_and_without_a_zone_in_a_list_is_refused_like_an_array(
        tmp_path, engine, frame, step, name, sample, make):
    steps = (double, step) if frame else (step,)
    handler = _handler(tmp_path, *steps, engine=engine, sample={**sample, "x": 1.0})
    record = {name: make([NAIVE, P2]), "x": 1.0}
    with pytest.raises(DecikitError, match="time zone") as one:
        _send(handler, record)
    with pytest.raises(DecikitError, match="time zone") as many:
        _send(handler, [record])
    assert str(one.value) == str(many.value)
    assert _send(handler, {name: make([P2, M530]), "x": 1.0})
    assert _send(handler, {name: make([NAIVE, NAIVE]), "x": 1.0})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("step", [shifts, as_event, as_dict, as_any], ids=lambda f: f.__name__)
def test_a_nested_datetime_output_of_an_array_keeps_the_offset_a_record_keeps(tmp_path, engine, step):
    handler = _handler(tmp_path, step, engine=engine, sample={"ts": NAIVE})
    rows = [{"ts": P2}, {"ts": M530}, {"ts": Z}]
    assert [r[step.__name__] for r in _send(handler, rows)] == [_send(handler, r)[step.__name__] for r in rows]
    assert [r[step.__name__] for r in _send(handler, rows[:1] * 2)] == [_send(handler, rows[0])[step.__name__]] * 2


def test_a_batch_whose_list_output_mixes_timestamps_with_and_without_a_zone_is_an_error(tmp_path):
    handler = _handler(tmp_path, mixed_list, sample={"ts": NAIVE})
    with pytest.raises(DecikitError, match="time zone"):
        _send(handler, [{"ts": P2}, {"ts": M530}])


def test_a_sample_request_mixing_timestamps_with_and_without_a_zone_fails_warm_up_clearly(tmp_path):
    with pytest.raises(DecikitError, match="mixes timestamps with and without a time zone"):
        _handler(tmp_path, event_clocks, sample={"events": [{"at": NAIVE}, {"at": P2}]})


def untyped_mix(ts: dt.datetime) -> Any:
    return [ts, ts.replace(tzinfo=None)]


def untyped_text(ts: dt.datetime) -> Any:
    return ts.isoformat()


def untyped_dict(ts: dt.datetime) -> dict:
    return {"hour": ts.hour, "when": ts.isoformat()}


@pytest.mark.parametrize("engine", ENGINES)
def test_an_untyped_output_holding_no_datetime_is_built_as_before(tmp_path, engine):
    handler = _handler(tmp_path, untyped_text, untyped_dict, engine=engine, sample={"ts": NAIVE})
    for stamp in (NAIVE, P2):
        rows = _send(handler, [{"ts": stamp}] * 2)
        assert [r["untyped_text"] for r in rows] == [stamp] * 2
        assert [r["untyped_dict"] for r in rows] == [{"hour": 10, "when": stamp}] * 2


@pytest.mark.parametrize("engine", ENGINES)
def test_an_untyped_output_mixing_naive_and_aware_datetimes_is_an_error_in_a_batch(tmp_path, engine):
    handler = _handler(tmp_path, untyped_mix, engine=engine, sample={"ts": NAIVE})
    with pytest.raises(DecikitError, match="time zone"):
        _send(handler, [{"ts": P2}, {"ts": M530}])


def clock_and_tag(ts: dt.datetime) -> Any:
    return [ts, "tag"]


@pytest.mark.parametrize("engine", ENGINES)
def test_an_untyped_output_holding_an_aware_time_beside_text_keeps_its_offset_in_a_batch(tmp_path, engine):
    handler = _handler(tmp_path, clock_and_tag, engine=engine, sample={"ts": NAIVE})
    assert _send(handler, {"ts": M530})["clock_and_tag"] == [M530, "tag"]
    assert [r["clock_and_tag"] for r in _send(handler, [{"ts": P2}, {"ts": M530}])] == [[P2, "tag"], [M530, "tag"]]
