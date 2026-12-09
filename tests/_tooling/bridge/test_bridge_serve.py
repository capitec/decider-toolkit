"""Every bridge reply is valid JSON."""
import io
import json

from decikit._tooling.bridge.bridge import Bridge


def _no_bare(token):
    raise AssertionError(f"bare {token} token in the reply")


def test_a_reply_holding_nan_or_infinity_is_valid_json():
    bridge = Bridge(io.StringIO())
    bridge._reply({"id": 1}, {"ok": True, "result": {"a": float("nan"), "b": [float("inf"), -float("inf")]}})
    line = bridge.out.getvalue()
    assert json.loads(line, parse_constant=_no_bare)["result"] == {
        "a": "NaN", "b": ["Infinity", "-Infinity"]}
