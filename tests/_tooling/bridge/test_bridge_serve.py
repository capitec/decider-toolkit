"""Bridge.serve answers every line with valid JSON and keeps reading after a bad one."""
import io
import json
import threading

from decikit._tooling.bridge.bridge import Bridge


def _no_bare(token):
    raise AssertionError(f"bare {token} token in the reply")


def _serve(lines):
    out = io.StringIO()
    t = threading.Thread(target=Bridge(out).serve, kwargs={"stdin": iter(lines)}, daemon=True)
    t.start()
    t.join(timeout=10)
    assert not t.is_alive(), "serve() is still blocked"
    return out.getvalue().splitlines()


def test_a_reply_holding_nan_or_infinity_is_valid_json():
    bridge = Bridge(io.StringIO())
    bridge._reply({"id": 1}, {"ok": True, "result": {"a": float("nan"), "b": [float("inf"), -float("inf")]}})
    line = bridge.out.getvalue()
    assert json.loads(line, parse_constant=_no_bare)["result"] == {
        "a": "NaN", "b": ["Infinity", "-Infinity"]}


def test_observer_values_and_replies_spell_non_finite_floats_alike():
    from decikit._tooling.bridge.observer import _jsonable

    values = [float("nan"), float("inf"), -float("inf")]
    bridge = Bridge(io.StringIO())
    bridge._reply({"id": 1}, {"ok": True, "result": values})
    assert [_jsonable(v) for v in values] == json.loads(bridge.out.getvalue())["result"] == ["NaN", "Infinity", "-Infinity"]


def test_a_bad_line_is_answered_and_the_next_request_still_served():
    lines = ["this is not json\n", "[1]\n", '{"id": 3, "cmd": "cancel", "target": []}\n', '{"id": 2, "cmd": "hello"}\n']
    replies = [json.loads(r) for r in _serve(lines)]
    assert [r["ok"] for r in replies if r["id"] is None] == [False, False, False]
    assert [r["id"] for r in replies][-1] == 2
