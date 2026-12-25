"""What a pipeline means, in plain Python: `expected(tree, rows)` is the output it must give.

Written from the documented rules (guide "Branches, loops and frame steps", architecture "Wiring"), not from the engine.
`run` says what every node wrote for one row; `Wiring` says which of those values the output holds. If a new wiring
feature needs more than a few lines here, question the feature.
"""
import inspect
import itertools
from functools import cache
from typing import Any, NamedTuple, get_type_hints

from decikit.types import Currency, Text
from tests.fuzz.nodes import Branch, Call, Each, Flow, Loop, everything, hands_on
from tests.fuzz.pool import FRAME_STEPS


class Refused(Exception):
    """The wiring rules refuse this pipeline."""


class Raises(Exception):
    """decikit must raise for this row."""


def expected(tree: Flow, rows: list[dict]) -> list[dict | None]:
    """The output of each row, or None where decikit must raise. A column the pipeline does not know passes through."""
    wiring, results = Wiring(tree), []
    for row in rows:
        try:
            run(tree, Scope(dict(row)), log := {})
            results.append({n: v for n, v in row.items() if n not in wiring.inputs}
                           | {n: value(w, row, log) for n, w in wiring.outputs.items() if w.path or n in row})
        except Raises:
            results.append(None)
    return results


class Scope:
    """Names in sight. A read falls through to the scope around it; a write stays here until the node hands it on."""

    def __init__(self, own: dict, around: "Scope | None" = None, flow: Flow | None = None) -> None:
        self.own, self.around = own, around
        self.reads, self.writes = (flow.reads, flow.writes) if flow else ({}, {})    # relabelled name -> name outside
        self.asked: dict[str, str | None] = {}      # input column -> the first step in here that reads it, if one does
        self.seen: set[str] = set()     # the input columns read in here, less those only a finished branch or loop read

    def get(self, name: str) -> Any:
        if name in self.own or self.around is None:
            return self.own.get(name)
        return self.around.get(self.reads.get(name, name))

    def sees(self, name: str) -> bool:
        """Whether `name` is an input column read before in sight of here. It stays one when an each hides the name."""
        return name in self.seen or self.around is not None and self.around.sees(self.reads.get(name, name))

    def read_as(self, name: str) -> str:
        """What a name read from here is called outside every relabelled flow."""
        if name in self.own:
            return self.written_as(name)
        return name if self.around is None else self.around.read_as(self.reads.get(name, name))

    def written_as(self, name: str) -> str:
        """What a name written here is called outside every relabelled flow."""
        return name if self.around is None else self.around.written_as(self.writes.get(name, name))

    def ask(self, name: str, step: str | None) -> None:
        self.asked[name] = self.asked.get(name) or step

    def asker(self, name: str) -> str | None:
        """The step that read the input column a write of `name` would replace, if nothing has written it since."""
        if name in self.own:
            return None
        here = self.asked.get(name) if self.read_as(name) == self.written_as(name) else None
        return (self.around and self.around.asker(self.writes.get(name, name))) or here


# ---- values: what every node writes for one row ----------------------------------------------------------------------

def run(node: Any, scope: Scope, log: dict, path: str = "") -> None:
    """Run `node` for one row: write its results into `scope`, and note them in `log`.

    `flow(step(halve, name="s1", output="y"), name="p")` on `{"a": 4.0}` leaves `{("/p/s1", "y"): 2.0}` in `log`. A
    branch also notes which arm it took: `{"/p/b": 0}`.
    """
    path = f"{path}/{node.name}"
    match node:
        case Call(fn=fn, reads=reads, out=out):
            values = {arg: scope.get(name) for arg, name in reads.items()}
            written = {out: FRAME_STEPS[fn](**values) if node.frame else call(fn, values)}
        case Flow():
            inner = Scope({}, scope, node)
            for child in node.nodes:
                run(child, inner, log, path)
            scope.own.update({node.writes.get(n, n): v for n, v in inner.own.items()})
            return
        case Branch(condition=condition, arms=arms):
            inner = Scope({}, scope)
            if isinstance(condition, Call):
                run(condition, inner, log, path)
            arm = log[path] = chosen(inner.get(getattr(condition, "out", condition)), node)
            if arm is not None:
                run(arms[arm], inner, log, path)
            written = {n: inner.get(n) for n in node.modifies}
        case Loop(condition=condition, body=body):
            written = {n: scope.get(n) for n in node.carries}
            for _ in range(node.most):
                inner = Scope(dict(written), scope)
                run(condition, Scope(test := {}, inner), log, path)
                if not test[condition.out]:
                    break
                run(body, inner, log, path)
                written = {n: inner.own[n] for n in node.carries}
        case Each(column=column, body=body):
            items = [dict(item) for item in scope.get(column) or []]
            for item in items:
                run(body, Scope(item), {})
            written = {node.out: items}
    scope.own.update(written)
    log.update({(path, n): v for n, v in written.items()})


def chosen(test: Any, node: Branch) -> int | None:
    """The arm a condition's value picks, or None for no arm."""
    if test is None and node.null_handling == "error":
        raise Raises(f"null condition in {node.name}")
    if test is None and node.null_handling != "otherwise":
        return [arm.name for arm in node.arms].index(node.null_handling)
    last = max(len(node.arms), 2) - 1       # a single arm has an empty one beside it
    arm = last if test is None else 1 - test if isinstance(test, bool) else test
    if arm > last:
        raise Raises(f"no arm {arm} in {node.name}")
    return arm if arm < len(node.arms) else None


def call(fn: Any, values: dict[str, Any]) -> Any:
    """Call a step's function: a null is refused, filled or passed as None, as the argument declares."""
    parameters, types = declared(fn)
    args = {}
    for name, p in parameters.items():
        given = values.get(name)
        if name not in values:
            given = p.default.default                       # a param at its default
        elif given is None and p.default is not p.empty:
            given = p.default.fill                          # missing_as
        elif given is None and not optional(types[name]):
            raise Raises(f"null for {name} of {fn.__name__}")
        elif given is not None and types[name] in (float, Text):
            given = types[name](given)
        args[name] = given
    result = fn(**args)
    return Currency(result) if result is not None and types["return"] in (Currency, Currency | None) else result


@cache
def declared(fn: Any) -> tuple[Any, dict[str, Any]]:
    return inspect.signature(fn).parameters, get_type_hints(fn)


def optional(annotation: Any) -> bool:
    return type(None) in getattr(annotation, "__args__", ())


# ---- wiring: which writer each output column comes from --------------------------------------------------------------

class Writer(NamedTuple):
    order: int           # 0 for an input column or an item's own field, then counting up in written order
    path: str | None     # the node that wrote it; None for an input column
    name: Any            # the name it wrote, or for a value the arms of a branch emit, a tuple of each arm's own Writer


def value(writer: Writer, row: dict, log: dict) -> Any:
    """What `writer` left for this row; null if it never ran.

    `Writer(1, "/p/s1", "y")` is `log["/p/s1", "y"]`. `Writer(5, "/p/b", (Writer(2, ...), None))` is what the first
    writer left if the branch `/p/b` took arm 0, and null if it took arm 1, which emits nothing.
    """
    if writer.path is None:
        return row.get(writer.name)
    if isinstance(writer.name, tuple):
        arm = log.get(writer.path)
        return None if arm is None or writer.name[arm] is None else value(writer.name[arm], row, log)
    return log.get((writer.path, writer.name))


class Wiring:
    """`inputs`: the columns the pipeline reads. `outputs`: output column -> its writer.

    The output is every input column, every value nothing reads and the emitted ones, less the dropped ones. A name has
    its last value there; one that stayed inside a branch or loop, the last one emitted.
    """

    def __init__(self, tree: Flow, item: bool = False) -> None:
        self.item = item        # `tree` is the body of an each, a pipeline of its own on one item
        self.clock = itertools.count(1)
        self.read: set[Writer] = set()
        self.dropped: set[Writer] = set()
        self.drops: set[str] = set()         # the names dropped, as called outside
        self.hidden: dict[str, str] = {}     # name, as called outside -> the finished branch, loop or each it stayed in
        row = Scope({n: Writer(0, "", n) for n in read_first(tree)} if item else {})
        emitted = self.walk(tree, row)
        self.inputs = set(row.asked)
        found = {n: Writer(0, None, n) for n in row.asked}
        found |= {n: w for n, w in row.own.items() if w not in self.read or n in row.asked}
        found |= {n: max(w, row.own.get(n, w), key=lambda w: w.order) for n, w in emitted.items()}
        if unknown := self.drops - found.keys():
            raise Refused(f"drops {unknown}, which the output does not have")
        self.outputs = {n: w for n, w in found.items() if w not in self.dropped}

    def walk(self, node: Any, scope: Scope, around: str = "") -> dict[str, Writer]:
        """Wire `node`: put what it hands on into `scope`, and return what it emits."""
        path, emitted = f"{around}/{node.name}", {}
        match node:
            case Call():
                for name in node.reads.values():
                    self.look(name, scope, path)
                self.write(node.out, scope, Writer(next(self.clock), path, node.out))
            case Flow():
                inner = Scope({}, scope, node)
                for child in node.nodes:
                    emitted |= self.walk(child, inner, path)
                for name in node.emits:
                    emitted[name] = self.emit(name, inner, path, emitted.get(name))
                self.drops |= {inner.read_as(name) for name in node.drops}
                for name in node.drops:
                    self.dropped.add(inner.get(name) or Writer(0, None, inner.read_as(name)))
                    self.dropped.update({emitted[name]} if name in emitted else ())
                self.leave(inner, scope, path, tuple(inner.own))
                scope.seen |= {node.reads.get(n, n) for n in inner.seen}
                for name, writer in inner.own.items():
                    self.put(node.writes.get(name, name), scope, writer)
                made_here = {n for n, w in emitted.items() if (w.path or "").startswith(path + "/")}
                emitted = {(node.writes if n in made_here else node.reads).get(n, n): w for n, w in emitted.items()}
            case Branch():
                test = Scope({}, scope)
                if isinstance(node.condition, Call):
                    self.walk(node.condition, test, path)
                else:
                    self.look(node.condition, test, path)
                arms = [Scope({}, test) for _ in node.arms]
                by_arm = [self.walk(arm, s, path) for arm, s in zip(node.arms, arms)]
                for name in node.modifies:
                    writes = [name in s.own for s in arms]
                    if not any(writes):
                        raise Refused(f"{path} modifies {name}, which no arm writes")
                    if not all(writes) or len(arms) == 1:       # the other rows keep the value from before
                        self.look(name, test, None)
                for s in (*arms, test):
                    self.leave(s, scope, path, node.modifies)
                for name in dict.fromkeys(n for e in by_arm for n in e):
                    writers = tuple(e.get(name) for e in by_arm)
                    one = len({w for w in writers if w}) == 1
                    emitted[name] = next(filter(None, writers)) if one else Writer(next(self.clock), path, writers)
                self.hand_on(node.modifies, scope, path, arms)
            case Loop():
                for name in node.carries:
                    self.look(name, scope, None)
                start = {n: Writer(next(self.clock), path, n) for n in node.carries}
                inner = Scope(dict(start), scope)
                self.walk(node.condition, test := Scope({}, inner), path)
                self.leave(test, inner, path)
                emitted = self.walk(node.body, inner, path)
                if any(inner.own[n] == start[n] for n in node.carries):
                    raise Refused(f"{path} carries a name its body never writes")
                self.leave(inner, scope, path, node.carries)
                self.hand_on(node.carries, scope, path, [inner])
                emitted |= {n: scope.own[n] for n in node.carries if n in emitted}
            case Each():
                self.look(node.column, scope, None)
                body = Wiring(node.body, item=True)
                self.hidden = {n: path for n in (*body.hidden, *hands_on(node.body))} | self.hidden
                self.write(node.out, scope, Writer(next(self.clock), path, node.out))
        return emitted

    def look(self, name: str, scope: Scope, reader: str | None) -> None:
        writer = scope.get(name)
        if writer is not None:
            self.read.add(writer)
            return
        hidden = self.hidden.get(scope.read_as(name)) or self.hidden.get(scope.written_as(name))
        if hidden and not scope.sees(name):
            raise Refused(f"{name} is read after {hidden}, which it stayed inside")
        scope.ask(name, reader)
        scope.seen.add(name)

    def write(self, name: str, scope: Scope, writer: Writer) -> None:
        if not self.item and scope.asker(name) not in (None, writer.path):
            raise Refused(f"{scope.asker(name)} reads the input column {name}, which {writer.path} writes later")
        self.put(name, scope, writer)

    def put(self, name: str, scope: Scope, writer: Writer) -> None:
        scope.own[name] = writer
        self.hidden.pop(scope.written_as(name), None)

    def emit(self, name: str, scope: Scope, path: str, inner: Writer | None) -> Writer:
        """The last value of `name`; `inner` is the one already emitted from inside the flow."""
        writer = scope.get(name)
        if writer is None and scope.written_as(name) in self.hidden and not scope.sees(name):
            raise Refused(f"{path} emits {name}, which stayed inside a branch, loop or each")
        if writer is None:
            scope.ask(name, None)
        column = Writer(0, None, scope.read_as(name))
        last = max(writer or column, inner or column, key=lambda w: w.order)
        self.dropped.discard(last)          # an emit brings back what a flow inside dropped
        return last

    def leave(self, inner: Scope, scope: Scope, path: str, handed_on: tuple = ()) -> None:
        for name, reader in inner.asked.items():
            scope.ask(inner.reads.get(name, name), reader)
        self.hidden |= {inner.written_as(n): path for n, w in inner.own.items() if n not in handed_on and w.order}

    def hand_on(self, names: tuple, scope: Scope, path: str, inner: list[Scope]) -> None:
        for name in names:
            self.put(name, scope, Writer(next(self.clock), path, name))
            if any(s.own.get(name) in self.dropped for s in inner):      # a drop goes out with the value
                self.dropped.add(scope.own[name])


def read_first(body: Flow) -> set[str]:
    """The names a step of an item's body reads before any step writes them, so fields of the item."""
    first, wrote = set(), set()
    for node in everything(body):
        if isinstance(node, Call):
            first |= {*node.reads.values()} - wrote
            wrote.add(node.out)
        elif isinstance(node, Branch) and isinstance(node.condition, str):
            first |= {node.condition} - wrote
    return first
