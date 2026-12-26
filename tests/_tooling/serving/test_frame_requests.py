"""A JSON array of requests answers like the same requests sent one by one."""
import datetime as dt
import json

import polars as pl
import pytest
from typing_extensions import NotRequired, TypedDict

from decikit.pipeline import missing_as
from decikit.pipeline.steps import flow, frame_step
from decikit.types import Columnar, Struct
from decikit.pipeline.config import JsonFileStore
from decikit._tooling.serving import RequestHandler
from decikit._tooling.serving._errors import InputParsingError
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


def income_spread(incomes: list[float]) -> float:
    return float(max(incomes) - min(incomes))


def balance_total(plain: list[Plain]) -> float:
    return float(sum(a["balance"] for a in plain))


@frame_step(reads={"score": float}, writes={"rank": float})
def rank(df):
    return df.with_columns(rank=pl.col("score").rank())


@PYTHON_PATH
@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
@pytest.mark.parametrize("steps", [(income_spread, balance_total), (income_spread, balance_total, rank)],
                         ids=["row steps", "frame step"])
def test_a_list_mixing_whole_and_fractional_numbers_is_answered_in_every_body_and_reply(tmp_path, steps, engine):
    # JSON writes 1.0 as 1. Staging scores the sample too, as a record and as a frame.
    record = {"score": 640, "incomes": [1, 2.5], "plain": [{"balance": 1}, {"balance": 2.5, "limit": 3}]}
    handler = _handler(tmp_path, *steps, sample=record, engine=engine)
    array = _send(handler, [record, {**record, "incomes": [4], "plain": [{"balance": 2}]}])
    assert [(r["income_spread"], r["balance_total"]) for r in array] == [(1.5, 3.5), (0.0, 2.0)]
    body = json.dumps(record).encode()
    for accept in ("application/json", "application/jsonl"):
        reply = json.loads(handler.process_fn(body, accept, "application/json").content)
        assert (reply["incomes"], reply["income_spread"], reply["balance_total"]) == ([1, 2.5], 1.5, 3.5)


@PYTHON_PATH
def test_a_reply_column_of_zoned_times_and_mixed_numbers_is_written(tmp_path):
    def echo(ts: dt.datetime) -> dict:
        return {"at": ts, "amounts": [1, 2.5]}

    body = json.dumps([{"ts": "2026-01-15T10:00:00+02:00"}]).encode()
    out = json.loads(_handler(tmp_path, echo).process_fn(body, "application/json", "application/json").content)
    assert out["echo"]["amounts"] == [1.0, 2.5]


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


@PYTHON_PATH
def test_an_array_mixing_timestamps_with_and_without_a_zone_is_a_parsing_error(tmp_path):
    handler = _handler(tmp_path, day_month)
    rows = [{"d": "2026-01-15", "ts": "2026-01-15T10:00:00"}, {"d": "2026-01-15", "ts": "2026-01-15T10:00:00Z"}]
    with pytest.raises(DecikitError, match="time zone"):
        _send(handler, rows)


def exposure(loan: float, arrears: float = missing_as(0.0)) -> float:
    return loan + arrears


def _lines(rows, kind) -> bytes:
    if kind == "text/csv":
        return "\n".join([",".join(rows[0]), *(",".join(map(str, r.values())) for r in rows)]).encode()
    return "\n".join(map(json.dumps, rows)).encode()


@PYTHON_PATH
@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
@pytest.mark.parametrize("kind, step, first, last", [
    ("application/jsonl", exposure, {"loan": 1.0}, {"loan": 1.0, "arrears": 50.0}),
    ("application/jsonl", shape_plain, {"plain": [{"balance": 1.0}]}, {"plain": [{"balance": 1.0, "limit": 5.0}]}),
    ("application/jsonl", exposure, {"loan": 1.0, "arrears": None}, {"loan": 1.0, "arrears": 50.5}),
    ("application/jsonl", exposure, {"loan": 1}, {"loan": 1.75}),
    ("text/csv", exposure, {"loan": 1}, {"loan": 1.75}),
], ids=["key", "nested-key", "value-after-nulls", "float-after-ints", "csv-float-after-ints"])
def test_a_key_or_type_first_sent_far_into_a_jsonl_or_csv_body_scores_as_in_a_json_array(
        tmp_path, kind, step, first, last, engine):
    handler = _handler(tmp_path, step, engine=engine)
    rows = [first] * 150 + [last]
    got = json.loads(handler.process_fn(_lines(rows, kind), "application/json", kind).content)
    assert got[-1][step.__name__] == _send(handler, last)[step.__name__]
    assert got == _send(handler, rows)


def amount(n: float) -> float:
    return n


def is_one(n: float) -> float:
    return 1.0 if n == 1 else 0.0


def ones(plain: list[Plain]) -> int:
    return sum(item["balance"] == 1 for item in plain)


def is_code(n: str | None) -> float:
    return 1.0 if n == "0071" else 0.0


def _csv(first, last) -> bytes:
    return "\n".join(["n,k", *[f"{first},0"] * 150, f"{last},0"]).encode()


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
@pytest.mark.parametrize("first, last, want", [
    ("1", " 2", 2.0), ("1", "+2", 2.0), ("1.0", " 2.5", 2.5), ("1.0", "nan", None), ("1.0", "Infinity", None)])
def test_a_number_spelled_unusually_far_into_a_csv_body_leaves_the_column_numeric(tmp_path, first, last, want, engine):
    handler = _handler(tmp_path, amount, is_one, engine=engine)
    got = json.loads(handler.process_fn(_csv(first, last), "application/json", "text/csv").content)
    assert [(r["amount"], r["is_one"]) for r in got] == [(1.0, 1.0)] * 150 + [(want, 0.0)]


@PYTHON_PATH
@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
@pytest.mark.parametrize("kind, step, body", [
    ("text/csv", is_one, _csv("1", "x")),
    ("application/jsonl", is_one, _lines([{"n": 1}] * 150 + [{"n": "x"}], "application/jsonl")),
    ("application/jsonl", ones,
     _lines([{"plain": [{"balance": 1}]}] * 150 + [{"plain": [{"balance": "x"}]}], "application/jsonl")),
], ids=["csv", "jsonl", "jsonl-nested"])
def test_text_far_into_a_number_column_is_a_parsing_error_not_a_text_column(tmp_path, kind, step, body, engine):
    with pytest.raises(InputParsingError, match="parse .x."):
        _handler(tmp_path, step, engine=engine).process_fn(body, "application/json", kind)


@PYTHON_PATH
@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
def test_a_csv_code_after_many_blank_rows_keeps_its_leading_zeros(tmp_path, engine):
    handler = _handler(tmp_path, is_code, engine=engine)
    got = json.loads(handler.process_fn(_csv("", "0071"), "application/json", "text/csv").content)
    assert [r["is_code"] for r in got] == [0.0] * 150 + [1.0]
