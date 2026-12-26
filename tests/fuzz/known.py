"""Open bugs. The random run does not fail on a pipeline that one of them matches, so keep `matches` narrow.

One whose name starts with "polars" explains a frame of that engine only. Each has its smallest example, which must
fail: `test_a_known_bug_is_still_open` goes red when somebody fixes the bug. Then delete the entry.
"""
from collections.abc import Callable
from typing import NamedTuple

from decikit.types import Currency
from tests.fuzz import pool
from tests.fuzz.generate import Case, refused
from tests.fuzz.harness import attempt, build
from tests.fuzz.nodes import Branch, Call, Each, Flow, Loop, everything, hands_on, inside
from tests.fuzz.reference import Wiring, read_first


class Bug(NamedTuple):
    why: str
    matches: Callable[[Case], bool]
    example: Case

    @property
    def name(self) -> str:
        return self.matches.__name__


def known(case: Case, way: str) -> list[str]:
    """The open bugs that may explain why this case fails one way, such as "fused record"."""
    return [bug.name for bug in (ACCEPTED if refused(case.tree) else KNOWN)
            if (way == "polars frame" or not bug.name.startswith("polars")) and bug.matches(case)]


def names(node: Flow, *roles: str) -> list[str]:
    """The row's names in the nodes under `node`, one entry for every place that reads, writes, keeps or lists one."""
    found = []
    for n in everything(node, items=False):
        match n:
            case Call():
                uses = {"read": n.reads.values(), "write": [n.out]}
            case Branch():
                uses = {"read": [n.condition] if isinstance(n.condition, str) else [], "write": n.modifies}
            case Loop():
                uses = {"read": n.carries, "write": n.carries}
            case Each():
                uses = {"read": [n.column], "write": [n.out]}
            case Flow():
                uses = {"emit": n.emits, "drop": n.drops}
                if n is not node:       # its own relabelling is outside it
                    uses |= {"read": n.reads.values(), "write": n.writes.values()}
        found += [name for role in roles or uses for name in uses.get(role, ())]
    return found


def written(node) -> set[str]:
    """Every name written in `node`, as what is around it calls that name."""
    found = {name for child in inside(node) for name in written(child)}
    return {node.writes.get(n, n) for n in found} if isinstance(node, Flow) else found | hands_on(node)


def hidden(node) -> set[str]:
    """The names with a value that stays inside a branch, loop or each in `node`, as what is around `node` calls them."""
    found = {name for child in inside(node) for name in hidden(child)}
    return {node.writes.get(n, n) for n in found} if isinstance(node, Flow) else found | written(node) - hands_on(node)


def flows(tree: Flow) -> list[Flow]:
    return [n for n in everything(tree, items=False) if isinstance(n, Flow)]


def relabel_onto_a_used_name(case: Case) -> bool:
    return any({*f.reads.values()} & {*names(f, "write"), *f.writes.values()} or {*f.writes.values()} & {*names(f)}
               for f in flows(case.tree))


def relabel_misses_a_name(case: Case) -> bool:
    kept = {name for f in flows(case.tree) for name in (*f.emits, *f.drops) if name not in hands_on(f)}
    return any({*f.reads} - {*names(f, "read")} or {*f.reads, *f.writes} & kept for f in flows(case.tree))


def inner_drop_deletes_a_later_value(case: Case) -> bool:
    dropped = {name for f in flows(case.tree) for name in f.drops}
    dropped |= {new for f in flows(case.tree) for old, new in (*f.reads.items(), *f.writes.items()) if old in dropped}
    return not dropped.isdisjoint(Wiring(case.tree).outputs)


def polars_reads_what_a_flow_emits_or_drops(case: Case) -> bool:
    nodes = everything(case.tree, items=False)
    after = [(f, nodes[i + len(everything(f, items=False)):]) for i, f in enumerate(nodes) if isinstance(f, Flow)]
    return any({new for n in (*f.emits, *f.drops) for new in (f.reads.get(n, n), f.writes.get(n, n))}
               & {*names(Flow("", tuple(rest)), "read")} for f, rest in after) and len(segments(case.tree)) > 1


def frame_step_reads_its_last_pass(case: Case) -> bool:
    return any(step.frame and {*step.reads.values()} & {*names(loop.body, "write")} - {*loop.carries}
               for loop in everything(case.tree) if isinstance(loop, Loop)
               for step in everything(loop.body) if isinstance(step, Call))


def tested_column_is_used_elsewhere(case: Case) -> bool:
    eaches = [n.body for n in everything(case.tree) if isinstance(n, Each)]
    everywhere = [name for part in (case.tree, *eaches) for name in names(Flow("", (part,)))]
    return any(isinstance(n, Branch) and everywhere.count(n.condition) > 1 for n in everything(case.tree))


def item_field_hides_a_column(case: Case) -> bool:
    fields = {name for n in everything(case.tree) if isinstance(n, (Branch, Loop))
              for each in everything(n) if isinstance(each, Each) for name in {*names(each.body)} - hands_on(each.body)}
    return bool(fields & {*names(case.tree)})


def arm_hides_the_name_it_changes(case: Case) -> bool:
    return any(hidden(arm) & hands_on(arm)
               for branch in everything(case.tree) if isinstance(branch, Branch) for arm in branch.arms)


def arms_emit_a_name_they_change(case: Case) -> bool:
    return any(sum(name in names(arm, "emit") for arm in branch.arms) > 1 and name not in hands_on(outer)
               for outer in everything(case.tree, items=False) if isinstance(outer, (Branch, Loop))
               for branch in everything(outer, items=False) if isinstance(branch, Branch)
               for name in branch.modifies)


def frame_step_after_a_renaming_each(case: Case) -> bool:
    renames = any(isinstance(n, Each) and n.out != n.column for n in everything(case.tree))
    return renames and has_frame_step(case.tree) and sum(len(row.get("items") or ()) for row in case.data) >= 1024


def unread_amount_beside_a_frame_step(case: Case) -> bool:
    amounts = {name for name in Wiring(case.tree).inputs if pool.ROW[name] is Currency}
    return has_frame_step(case.tree) and not amounts <= {*names(case.tree, "read")}


def nothing_left_after_a_frame_step(case: Case) -> bool:
    return not Wiring(case.tree).outputs and has_frame_step(case.tree)


def arm_writes_the_column_its_branch_tests(case: Case) -> bool:
    return any(n.condition in names(Flow("", n.arms), "write") for n in everything(case.tree) if isinstance(n, Branch))


def each_reads_a_field_of_a_hidden_name(case: Case) -> bool:
    nodes = everything(case.tree)
    fields = {name for n in nodes if isinstance(n, Each) for name in read_first(n.body)}
    return any(isinstance(n, Call) and n.out in fields - hands_on(inner)
               for inner in nodes if isinstance(inner, (Branch, Loop, Each)) for n in everything(inner))


def has_frame_step(tree: Flow) -> bool:
    return any(isinstance(n, Call) and n.frame for n in everything(tree))


def segments(tree: Flow) -> tuple:
    """The parts that the polars engine cuts a pipeline into; none if it refuses the pipeline."""
    return getattr(attempt(lambda: build(tree, "polars")), "segments", ())


def _flow(*nodes, name="p", **fields) -> Flow:
    return Flow(name, nodes, **fields)


TEST = Call("t", pool.above, {"a": "x"}, "test")
HALVE = Call("h", pool.halve, {"a": "y"}, "z")
ZERO = Call("o", pool.zero, {}, "z")
KNOWN = [
    Bug("relabel onto a name the flow also uses inside merges the two values", relabel_onto_a_used_name,
        Case(_flow(ZERO._replace(out="x"), HALVE, reads={"y": "x"}), [{"x": 8.0}])),
    Bug("relabel leaves out a name that only a one-arm branch keeps, and renames an emitted input column wrongly",
        relabel_misses_a_name, Case(_flow(HALVE, emits=("y",), reads={"y": "x"}), [{"x": 8.0}])),
    Bug("drop on an inner flow also deletes a value of that name written after it", inner_drop_deletes_a_later_value,
        Case(_flow(_flow(HALVE, name="f", drops=("z",)), ZERO), [{"y": 8.0}])),
    Bug("polars, where it cuts the pipeline in two: a later step reads what an inner flow emits or drops, not the "
        "value in sight", polars_reads_what_a_flow_emits_or_drops,
        Case(_flow(HALVE,
                   Branch("b", TEST, (_flow(ZERO, Call("i", pool.one, {}, "n"), name="a", emits=("z",)),), ("n",)),
                   Call("d", pool.doubled, {"a": "y"}, "v"), Call("r", pool.halve, {"a": "z"}, "w")),
             [{"x": 2.0, "y": 8.0, "n": 3}])),
    Bug("a frame step in a loop reads the value a name had after the last pass, though the loop does not carry it",
        frame_step_reads_its_last_pass,
        Case(_flow(Loop("l", TEST, _flow(Call("d", pool.doubled, {"a": "y"}, "y"), ZERO, name="b", emits=("y",)),
                        ("z",), 2)), [{"x": 2.0, "y": 1.0, "z": 1.0}])),
    Bug("a column that branch(\"flag\", ...) tests by name is refused in a step after it",
        tested_column_is_used_elsewhere,
        Case(_flow(Branch("b", "f", (_flow(HALVE, name="a"),), ("z",)), Call("o", pool.flip, {"f": "f"}, "g")),
             [{"f": True, "y": 8.0, "z": 0.0}])),
    Bug("a field that an each reads inside a branch or loop hides the row's own column of that name",
        item_field_hides_a_column,
        Case(_flow(Branch("b", TEST, (_flow(Each("e", "items", _flow(Call("s", pool.tag, {"s": "s"}, "f"), name="i"),
                                                 "scored"), name="a"),), ("scored",)),
                   Call("o", pool.is_code, {"s": "s"}, "g")), [{"x": 0.0, "s": "abc", "items": [], "scored": []}])),
    Bug("a branch or its next arm cannot read a column when an arm writes the name and hides another value of it",
        arm_hides_the_name_it_changes,
        Case(_flow(Branch("b", TEST, (_flow(HALVE, Branch("c", TEST, (_flow(HALVE, Call("o", pool.one, {}, "n"),
                                                                            name="d"),), ("n",)), name="a"),), ("z",))),
             [{"x": 0.0, "y": 8.0, "z": 1.0, "n": 3}])),
    Bug("two arms emit a name their branch also hands on, inside a branch or loop that does not: null, not the value",
        arms_emit_a_name_they_change,
        Case(_flow(Branch("b", TEST, (_flow(Branch("c", TEST, (_flow(HALVE, name="d", emits=("z",)),
                                                               _flow(ZERO, name="e", emits=("z",))), ("z",)),
                                            Call("i", pool.one, {}, "n"), name="a"),), ("n",))),
             [{"x": 2.0, "y": 8.0, "n": 3}])),
    Bug("after an each with an output name of its own, a frame step reads that output in place of the list it was made "
        "from, on a batch of 1,024 items or more", frame_step_after_a_renaming_each,
        Case(_flow(Each("e", "items", _flow(Call("s", pool.one, {}, "k"), name="i"), "scored"),
                   Call("d", pool.first_k, {"a": "items"}, "n")),
             [{"items": [dict.fromkeys(pool.ITEM) | {"k": 5}] * 512}] * 2)),
    Bug("a record gives back a Currency that no step reads as a float, when a frame step ran",
        unread_amount_beside_a_frame_step,
        Case(_flow(Call("d", pool.doubled, {"a": "y"}, "z"), emits=("m",)), [{"y": 8.0, "m": Currency("0.1")}])),
    Bug("a record gives OutOfBoundsError when a frame step ran and every output is dropped",
        nothing_left_after_a_frame_step,
        Case(_flow(Call("d", pool.doubled, {"a": "y"}, "z"), drops=("y", "z")), [{"y": 8.0}])),
]
ACCEPTED = [    # pipelines that the wiring rules refuse and the engine runs
    Bug("an arm may write the column that branch(\"flag\", ...) tests by name, though a condition step may not read it",
        arm_writes_the_column_its_branch_tests,
        Case(_flow(Branch("b", "f", (_flow(Call("o", pool.odd, {"n": "n"}, "f"), name="a"),), ("f",))), [])),
    Bug("a name that stayed inside a branch, loop or each is read as an input column after an each with a field of "
        "that name", each_reads_a_field_of_a_hidden_name,
        Case(_flow(Branch("b", TEST, (_flow(ZERO, Call("i", pool.one, {}, "k"), name="a"),), ("z",)),
                   Each("e", "items", _flow(Call("s", pool.shorten, {"n": "k"}, "x"), name="i"), "scored"),
                   Call("o", pool.shorten, {"n": "k"}, "n")), [])),
]
