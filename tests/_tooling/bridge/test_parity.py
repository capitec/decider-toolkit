"""A flow stepped through the bridge to the end gives what run() gives, in every engine mode."""
from polars.testing import assert_frame_equal

from decikit._tooling.bridge.bridge import Bridge
from decikit.lab.testing import assert_equivalent

FLOW = """from decikit.pipeline import flow, param


def net(a: float, b: float) -> float:
    return a - b


def scaled(net: float, factor: float = param(2.0, ge=0)) -> float:
    return net * factor


pipeline = flow(net, scaled, name="f")
SAMPLE = [{"a": 10.0, "b": 3.0}, {"a": 20.0, "b": 1.0}]
"""


def test_a_flow_stepped_through_the_bridge_matches_every_engine_exactly(tmp_path):
    f = tmp_path / "flow.py"
    f.write_text(FLOW)
    b = Bridge()
    b.start(str(f))
    while not b.handle({"cmd": "resume"})["finished"]:
        pass
    expected = assert_equivalent(b.original, b.session.frame, b.doc)
    assert_frame_equal(b.session.output(), expected, check_exact=True)
    assert expected["scaled"].to_list() == [14.0, 38.0]
