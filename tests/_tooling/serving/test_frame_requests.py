"""A JSON array of requests answers like the same requests sent one by one."""
import datetime as dt
import json

import pytest
from typing_extensions import NotRequired, TypedDict

from decikit.pipeline.steps import flow
from decikit.types import Columnar, Struct
from decikit.pipeline.config import JsonFileStore
from decikit._tooling.serving import RequestHandler
from decikit.exceptions import DecikitError
from decikit.analytics.trees import TreeConfig


# list-of-dict / struct-or-None inputs have no kernel type: these steps run in Python by design
PYTHON_PATH = pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")


class Account(TypedDict):
    balance: float
    limit: NotRequired[float]
    note: NotRequired[str | None]
    opened: NotRequired[dt.date]
    tags: NotRequired[list[str]]


class Plain(TypedDict):
    balance: float
    limit: NotRequired[float]


def shape(accounts: list[Account]) -> str:
    return json.dumps([sorted(a) for a in accounts])


def shape_plain(plain: list[Plain]) -> str:
    return json.dumps([sorted(a) for a in plain])


def maybe(accounts: list[Account], bonus: float | None, kind: str) -> str:
    return f"{kind}:{bonus}:{len(accounts)}"


def _handler(tmp_path, *steps, sample=None, engine="fused"):
    store = JsonFileStore(basepath=str(tmp_path / "configs"))
    store.create_version({"params": {}})
    if sample is not None:
        (tmp_path / "sample.json").write_text(json.dumps(sample))
    handler = RequestHandler(store, lambda: flow(*steps, name="f"),
                             sample_request=None if sample is None else str(tmp_path / "sample.json"), engine=engine)
    handler.stage()
    handler.activate()
    return handler


def _send(handler, body) -> list | dict:
    return json.loads(handler.process_fn(json.dumps(body).encode(), "application/json", "application/json").content)


DATED = {"accounts": [{"balance": 1.0, "opened": "2026-01-01"}, {"balance": 2.0, "limit": 5.0, "tags": ["a"]}]}
PLAIN = {"plain": [{"balance": 1.0}, {"balance": 2.0, "limit": 5.0}]}


@PYTHON_PATH
@pytest.mark.parametrize("step, request_", [(shape, DATED), (shape_plain, PLAIN)])
def test_a_not_required_key_left_out_is_absent_for_the_step_in_an_array_as_in_a_record(tmp_path, step, request_):
    handler = _handler(tmp_path, step)
    out = step.__name__
    single = _send(handler, request_)[out]
    assert _send(handler, [request_, request_]) and [r[out] for r in _send(handler, [request_, request_])] == [single, single]
    assert "limit" not in json.loads(single)[0]


@PYTHON_PATH
def test_an_array_mixing_records_with_and_without_a_not_required_list_matches_records(tmp_path):
    handler = _handler(tmp_path, shape)
    rows = [{"accounts": [{"balance": 1.0}]}, {"accounts": [{"balance": 2.0, "tags": ["x"], "limit": 3.0}]}]
    assert [r["shape"] for r in _send(handler, rows)] == [_send(handler, r)["shape"] for r in rows]


@PYTHON_PATH
def test_a_required_key_sent_as_null_in_an_array_is_refused_naming_row_and_field(tmp_path):
    handler = _handler(tmp_path, shape)
    rows = [{"accounts": [{"balance": 1.0}]}, {"accounts": [{"balance": None}]}]
    with pytest.raises(Exception, match=r"row 1 field 0.balance"):
        _send(handler, rows)


@PYTHON_PATH
def test_a_wrong_type_that_is_not_a_date_is_not_blamed_on_dates(tmp_path):
    handler = _handler(tmp_path, shape)
    rows = [{"accounts": [{"balance": "lots"}]}, {"accounts": [{"balance": 1.0}]}]
    with pytest.raises(Exception) as e:
        _send(handler, rows)
    assert "balance" in str(e.value) and "ISO" not in str(e.value) and "dates" not in str(e.value)


@PYTHON_PATH
def test_a_bad_date_in_an_array_still_says_to_send_iso_strings(tmp_path):
    handler = _handler(tmp_path, shape)
    with pytest.raises(Exception, match="ISO strings"):
        _send(handler, [{"accounts": [{"balance": 1.0, "opened": "31/01/2026"}]}] * 2)


class Priced(TypedDict):
    price: float
    qty: NotRequired[float]


def priced_total(items: Columnar[Priced]) -> float:
    t = 0.0
    for j in range(len(items.price)):
        t += items.price[j] * items.qty[j]
    return t


class Applicant(TypedDict):
    income: float
    bonus: NotRequired[float]


def income(applicant: Struct[Applicant] | None) -> float:
    return -1.0 if applicant is None else applicant["income"]


@PYTHON_PATH
@pytest.mark.parametrize("step, rows", [
    (priced_total, [{"items": [{"price": 2.0, "qty": 3.0}]}, {"items": [{"price": 5.0, "qty": 1.0}]}]),
    (income, [{"applicant": {"income": 1.0, "bonus": 2.0}}, {"applicant": None}, {"applicant": {"income": 3.0}}]),
])
def test_an_array_for_a_columnar_or_optional_struct_input_with_a_not_required_key_matches_records(tmp_path, step, rows):
    handler = _handler(tmp_path, step, sample=rows[0])
    out = step.__name__
    assert [r[out] for r in _send(handler, rows)] == [_send(handler, r)[out] for r in rows]


@PYTHON_PATH
def test_an_optional_input_and_a_nullable_key_keep_their_null_in_an_array_as_in_a_record(tmp_path):
    handler = _handler(tmp_path, maybe)
    body = {"accounts": [{"balance": 1.0, "note": None}, {"balance": 2.0, "note": "n"}], "bonus": None, "kind": "k"}
    assert _send(handler, [body, {**body, "bonus": 2.0}]) and [r["maybe"] for r in _send(handler, [body, {**body, "bonus": 2.0}])] == [
        _send(handler, body)["maybe"], _send(handler, {**body, "bonus": 2.0})["maybe"]]


class Signals(TypedDict):
    score: float
    velocity: NotRequired[float]


def f0(signals: Signals) -> float:
    return signals["score"]


def f1(signals: Signals) -> float:
    return signals.get("velocity", -1.0)


@PYTHON_PATH
def test_an_array_feeding_a_split_tree_from_not_required_keys_matches_records(tmp_path):
    leaf = {"type": "leaf", "result_idx": 0}
    rules = [{"meta": {"name": f"R{k}"}, "rule": {"type": "unary", "then": leaf,
                                                   "condition": {"op": ">", "feature": f"f{k % 2}", "threshold": k - 2}}}
             for k in range(5)]
    tree = TreeConfig(name="rules", part_outputs=2, tree={
        "type": "prioritized_flat_rule", "mode": "all", "rules": rules,
        "output": {"data": [{"hit": True}], "default": {"hit": False}, "dtypes": [["hit", "Boolean"]]}})
    rows = [{"signals": {"score": 3.0}}, {"signals": {"score": 0.0, "velocity": 5.0}}, {"signals": {"score": 1.5}}]
    handler = _handler(tmp_path, f0, f1, tree, sample=rows[0])
    hits = [f"R{k}.hit" for k in range(5)]
    assert len([c for c in handler.module_fn().executable.plan.calls if "part_" in c.node.origin.path]) == 3
    assert [[r[h] for h in hits] for r in _send(handler, rows)] == [[_send(handler, r)[h] for h in hits] for r in rows]


def day_month(d: dt.date, ts: dt.datetime) -> float:
    return d.day * 100.0 + d.month


@PYTHON_PATH
@pytest.mark.parametrize("record", [
    {"d": "03/04/2026", "ts": "2026-01-15T10:00:00"},
    {"d": "2026-1-5", "ts": "2026-01-15T10:00:00"},
    {"d": "2026-01-15", "ts": "2026-01-15T10:00:00Z"},
    {"d": "2026-01-15", "ts": "2026-01-15T10:00:00+02:00"},
    {"d": "2026-01-15", "ts": "2026-01-15T10:00:00"},
    {"d": "2026-01-15", "ts": "2026-01-15 10:00:00+02:00"},
    {"d": "2026-01-15", "ts": "2026-01-15T10:00:00.1234567Z"},
    {"d": "2026-01-15", "ts": "2026-13-01T10:00:00"},
    {"d": "2026-01-15", "ts": "2026-01-15T23:59:60"},
    {"d": "2026-02-30", "ts": "2026-01-15T10:00:00"},
])
def test_an_array_accepts_and_refuses_the_same_date_strings_as_a_record(tmp_path, record):
    handler = _handler(tmp_path, day_month)
    outcomes = []
    for body in (record, [record, record]):
        try:
            out = _send(handler, body)
            outcomes.append(out["day_month"] if isinstance(out, dict) else [r["day_month"] for r in out])
        except Exception as e:
            outcomes.append(type(e))
    single, many = outcomes
    assert many == ([single] * 2 if isinstance(single, float) else single)


def clock(ts: dt.datetime) -> str:
    return f"{ts.hour}|{ts.utcoffset()}|{ts.tzinfo!r}"


def clock_if_any(ts: dt.datetime | None) -> str:
    return "none" if ts is None else clock(ts)


class Event(TypedDict):
    at: dt.datetime


def event_clocks(events: list[Event]) -> str:
    return ",".join(clock(e["at"]) for e in events)


STAMPS = ["2026-01-15T10:00:00", "2026-01-15T10:00:00Z", "2026-01-15T10:00:00+02:00", "2026-01-15T10:00:00-05:30",
          "2026-01-15T10:00:00.5+02:00", "2026-01-15 10:00:00-05:30"]


@PYTHON_PATH
@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
def test_an_array_hands_a_step_the_datetime_a_record_gets(tmp_path, engine):
    handler = _handler(tmp_path, clock, engine=engine)
    for stamp in STAMPS:
        record = _send(handler, {"ts": stamp})["clock"]
        assert [r["clock"] for r in _send(handler, [{"ts": stamp}] * 2)] == [record] * 2
    assert _send(handler, {"ts": STAMPS[2]})["clock"].startswith("10|2:00:00|")


@PYTHON_PATH
@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
def test_every_row_of_a_mixed_array_keeps_the_offset_it_was_sent_with(tmp_path, engine):
    handler = _handler(tmp_path, clock_if_any, engine=engine)
    rows = [{"ts": s} for s in STAMPS] + [{"ts": None}, {"ts": STAMPS[2]}]
    answers = [_send(handler, r)["clock_if_any"] for r in rows]
    assert [r["clock_if_any"] for r in _send(handler, rows)] == answers
    assert len(set(answers)) == 5


@PYTHON_PATH
@pytest.mark.parametrize("content_type, body", [
    ("application/jsonl", "\n".join(json.dumps({"ts": s}) for s in STAMPS[1:4])),
    ("text/csv", "ts\n" + "\n".join(STAMPS[1:4])),
])
def test_other_text_formats_keep_the_offset_too(tmp_path, content_type, body):
    handler = _handler(tmp_path, clock)
    want = [_send(handler, {"ts": s})["clock"] for s in STAMPS[1:4]]
    got = json.loads(handler.process_fn(body.encode(), "application/json", content_type).content)
    assert [r["clock"] for r in got] == want


@PYTHON_PATH
def test_datetimes_inside_an_array_item_keep_their_offsets(tmp_path):
    handler = _handler(tmp_path, event_clocks)
    items = [{"events": [{"at": s} for s in STAMPS[:4]]}, {"events": [{"at": STAMPS[2]}]}]
    want = [_send(handler, item)["event_clocks"] for item in items]
    assert [r["event_clocks"] for r in _send(handler, items)] == want
    assert "10|2:00:00|" in want[1]


@PYTHON_PATH
@pytest.mark.parametrize("accept", ["application/json", "application/jsonl", "text/csv", "application/x-parquet",
                                    "application/vnd.apache.arrow.stream"])
def test_an_array_with_offsets_can_be_answered_in_every_format(tmp_path, accept):
    handler = _handler(tmp_path, clock)
    body = json.dumps([{"ts": STAMPS[2]}, {"ts": STAMPS[3]}]).encode()
    assert handler.process_fn(body, accept, "application/json").content


@PYTHON_PATH
def test_the_echoed_input_of_an_array_is_the_text_a_record_echoes(tmp_path):
    handler = _handler(tmp_path, clock)
    assert [r["ts"] for r in _send(handler, [{"ts": STAMPS[2]}, {"ts": STAMPS[3]}])] == STAMPS[2:4]
    assert _send(handler, {"ts": STAMPS[2]})["ts"] == STAMPS[2]
