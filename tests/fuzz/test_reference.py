"""One small pipeline for each wiring rule, with its answer worked out by hand from the docs, so that `reference` cannot
drift until it agrees with the engine."""
import pytest

from tests.fuzz import pool
from tests.fuzz.nodes import Branch, Call, Each, Flow, Loop
from tests.fuzz.reference import Refused, Wiring, expected


def flow(*nodes, name="p", **fields):
    return Flow(name, nodes, **fields)


def halve(read, out, name="halve"):
    return Call(name, pool.halve, {"a": read}, out)


def shorten(read, out, name="shorten"):
    return Call(name, pool.shorten, {"n": read}, out)


POSITIVE = Call("positive", pool.above, {"a": "x"}, "test")      # x > 1
ODD = Call("odd", pool.odd, {"n": "n"}, "test")                 # null for a null
ZERO = Call("zero", pool.zero, {}, "z")

RULES = {
    "a column the pipeline does not know passes through": (
        flow(halve("x", "y")), [({"x": 8.0, "s": "abc"}, {"x": 8.0, "s": "abc", "y": 4.0})]),
    "a name has its last value, and a value only read on the way is left out": (
        flow(halve("x", "x", "a"), halve("x", "y", "b"), halve("y", "z", "c")),
        [({"x": 8.0}, {"x": 4.0, "z": 1.0})]),
    "a null is refused, filled or passed on, as the argument declares": (
        flow(shorten("n", "k"), Call("b", pool.blend, {"a": "x", "n": "n"}, "y"),
             Call("a", pool.add, {"a": "z", "b": "x"}, "z")),
        [({"n": None, "x": 1.0, "z": 1.0}, None),
         ({"n": 5, "x": None, "z": 1.0}, {"n": 5, "x": None, "k": 2, "y": 1.25, "z": -1.0}),
         ({"n": 5, "x": 6.0, "z": None}, {"n": 5, "x": 6.0, "k": 2, "y": 6.0, "z": None})]),
    "a row no arm runs on keeps the value from before, or null": (
        flow(Branch("b", POSITIVE, (flow(halve("y", "y"), ZERO, name="arm"),), ("y", "z"))),
        [({"x": 2.0, "y": 8.0}, {"x": 2.0, "y": 4.0, "z": 0.0}),
         ({"x": 0.0, "y": 8.0}, {"x": 0.0, "y": 8.0, "z": None})]),
    "a name outside modifies stays in the branch": (
        flow(Branch("b", POSITIVE, (flow(halve("y", "w"), ZERO, name="arm"),), ("z",))),
        [({"x": 2.0, "y": 8.0}, {"x": 2.0, "y": 8.0, "z": 0.0})]),
    "a null condition is an error": (
        flow(Branch("b", ODD, (flow(ZERO, name="arm"), flow(halve("x", "z"), name="other")), ("z",))),
        [({"n": None, "x": 8.0}, None), ({"n": 3, "x": 8.0}, {"n": 3, "x": 8.0, "z": 0.0})]),
    "a null condition with otherwise takes the last arm": (
        flow(Branch("b", ODD, (flow(ZERO, name="arm"), flow(halve("x", "z"), name="other")), ("z",), "otherwise")),
        [({"n": None, "x": 8.0}, {"n": None, "x": 8.0, "z": 4.0})]),
    "a null condition with an arm's name takes that arm": (
        flow(Branch("b", ODD, (flow(ZERO, name="arm"), flow(halve("x", "z"), name="other")), ("z",), "arm")),
        [({"n": None, "x": 8.0}, {"n": None, "x": 8.0, "z": 0.0})]),
    "each row has the value its own arm emits, or null": (
        flow(Branch("b", POSITIVE, (flow(halve("y", "w"), ZERO, name="arm", emits=("w",)), flow(ZERO, name="other")),
                    ("z",))),
        [({"x": 2.0, "y": 8.0}, {"x": 2.0, "y": 8.0, "z": 0.0, "w": 4.0}),
         ({"x": 0.0, "y": 8.0}, {"x": 0.0, "y": 8.0, "z": 0.0, "w": None})]),
    "a loop runs while its condition holds, at most max_iterations times": (
        flow(Loop("l", POSITIVE, flow(halve("x", "x"), name="body"), ("x",), 3)),
        [({"x": 4.0}, {"x": 1.0}), ({"x": 64.0}, {"x": 8.0}), ({"x": None}, {"x": None})]),
    "an emitted carry is the value the loop hands on": (
        flow(Loop("l", POSITIVE, flow(halve("x", "x"), name="body", emits=("x",)), ("x",), 3)),
        [({"x": 4.0}, {"x": 1.0}), ({"x": 0.5}, {"x": 0.5})]),
    "a name outside carries starts every pass from its value before the loop": (
        flow(Loop("l", POSITIVE, flow(halve("x", "x"), halve("y", "y", "own"), name="body", emits=("y",)), ("x",), 3)),
        [({"x": 4.0, "y": 8.0}, {"x": 1.0, "y": 4.0})]),
    "an item's names are its own": (
        flow(halve("x", "y"), Each("e", "items", flow(shorten("x", "y"), name="item"), "scored")),
        [({"x": 8.0, "items": [{"x": 5}, {"x": 2}]},
          {"x": 8.0, "y": 4.0, "items": [{"x": 5}, {"x": 2}], "scored": [{"x": 5, "y": 2}, {"x": 2, "y": 1}]}),
         ({"x": 8.0, "items": None}, {"x": 8.0, "y": 4.0, "items": None, "scored": []})]),
    "a column read before an each is still in sight after it, whatever its items write": (
        flow(halve("x", "y"), Each("e", "items", flow(shorten("x", "x"), name="item"), "scored"), halve("x", "z", "c")),
        [({"x": 8.0, "items": [{"x": 5}, {"x": 2}]},
          {"x": 8.0, "y": 4.0, "items": [{"x": 5}, {"x": 2}], "scored": [{"x": 2}, {"x": 1}], "z": 4.0})]),
    "a column read before an each can be emitted after it": (
        flow(halve("x", "y"), Each("e", "items", flow(shorten("x", "x"), name="item"), "scored"), emits=("x",)),
        [({"x": 8.0, "items": [{"x": 5}]}, {"x": 8.0, "y": 4.0, "items": [{"x": 5}], "scored": [{"x": 2}]})]),
    "drop takes away the value its flow leaves, not one written later": (
        flow(flow(halve("x", "z"), name="inner", drops=("z", "x")), Call("zero", pool.zero, {}, "z")),
        [({"x": 8.0}, {"z": 0.0})]),
    "drop takes away a name that a branch hands on and its arms emit": (
        flow(Branch("b", POSITIVE, (flow(halve("y", "z"), name="a1", emits=("z",)),
                                    flow(ZERO, name="a2", emits=("z",))), ("z",)), drops=("z",)),
        [({"x": 2.0, "y": 8.0}, {"x": 2.0, "y": 8.0})]),
    "an emit brings back what a flow inside dropped": (
        flow(flow(halve("x", "z"), name="inner", drops=("z",)), emits=("z",)), [({"x": 8.0}, {"x": 8.0, "z": 4.0})]),
    "relabel changes the names at the edge of the flow, not inside it": (
        flow(halve("x", "y"), flow(ZERO, halve("x", "w", "b"), name="inner", reads={"x": "y"}, writes={"w": "x2"})),
        [({"x": 8.0}, {"x": 8.0, "z": 0.0, "x2": 2.0})]),
    "a flow may read a column and then write that name, if the name is another one outside": (
        flow(flow(halve("x", "y"), halve("y", "x", "b"), name="inner", writes={"x": "x2"})),
        [({"x": 8.0}, {"x": 8.0, "x2": 2.0})]),
    "a frame step works on each row like any other": (
        flow(Call("d", pool.doubled, {"a": "x"}, "y"), halve("y", "z")),
        [({"x": 8.0}, {"x": 8.0, "z": 8.0}), ({"x": None}, None)]),
}

REFUSED = {
    "a step reads what stayed inside an each, and nothing read the column before": flow(
        Each("e", "items", flow(shorten("x", "x"), name="item"), "scored"), halve("x", "z")),
    "a step reads what stayed inside an each, and only a branch read the column before": flow(
        Branch("b", POSITIVE, (flow(ZERO, name="arm"),), ("z",)),
        Each("e", "items", flow(shorten("x", "x"), name="item"), "scored"), halve("x", "y")),
    "a step reads what stayed inside a branch": flow(
        Branch("b", POSITIVE, (flow(halve("x", "y"), ZERO, name="arm"),), ("z",)), halve("y", "w", "after")),
    "a step writes an input column that another step read before": flow(halve("x", "y"), Call("z", pool.zero, {}, "x")),
    "an arm writes the input column its condition reads": flow(
        Branch("b", POSITIVE, (flow(halve("x", "x"), name="arm"),), ("x",))),
    "a branch modifies a name no arm writes": flow(Branch("b", POSITIVE, (flow(ZERO, name="arm"),), ("y",))),
    "a loop carries a name its body never writes": flow(Loop("l", POSITIVE, flow(ZERO, name="body"), ("y",), 3)),
    "a drop of a value that another step reads": flow(halve("x", "y", "a"), halve("y", "z", "b"), drops=("y",)),
}


@pytest.mark.parametrize("tree, rows", RULES.values(), ids=RULES)
def test_the_reference_gives_the_answer_worked_out_by_hand(tree, rows):
    assert expected(tree, [row for row, _ in rows]) == [answer for _, answer in rows]


@pytest.mark.parametrize("tree", REFUSED.values(), ids=REFUSED)
def test_the_reference_refuses_what_the_docs_refuse(tree):
    with pytest.raises(Refused):
        Wiring(tree)
