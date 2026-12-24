from __future__ import annotations

import difflib
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, get_args, get_origin

from typing_extensions import is_typeddict

from decikit.pipeline._engine.ir.decls import Input, base_annotation
from decikit.types.nested import struct_item
from decikit.pipeline._engine.types import columnar_item, decimal_info, decimal_scale, item_schema
from decikit.pipeline._engine.ir.nodes import (BranchNode, CallNode, IRNode, LoopNode, ScatterGatherNode, SequenceNode,
                                     iter_nodes)
from decikit.pipeline._engine.wiring.plan import (Branch, Call, Carry, Loop, Merge, Plan, Resolved, ScatterGather, Sequence,
                                        NodeVersion, as_read, own_steps, read_first, start_type, typed_inputs)
from decikit.exceptions import WiringError
from decikit._utils.suggest import TYPO_CUTOFF, hint, suggest


def resolve(ir: Any) -> Plan:
    """Bind every name in an IR to the version it reads, and check the wiring.

    Written order is execution order: a node reads the latest version of each
    name, and every write is kept as a new version. A name nothing has
    produced yet is a pipeline input column. One within two edits of a name
    produced earlier is taken as a typo and raised with a suggestion; one
    merely similar is read as an input column with a warning. Accepts an IR
    node or anything `to_ir` accepts.

    Raises `WiringError` (a `ValueError`), naming the node path, for: a likely
    typo, readers declaring one input column with different types, a table
    or tree reading as `int` a value a step writes as `float`, a node
    reading an input column that a later node overwrites, a read or bare
    emit of a name written only inside a branch arm, branch condition or loop
    body that doesn't pass it on, an emit or drop of a name close to an
    existing one but not it, a drop of a value only used internally, a
    `name@path` whose path produces no such name, a `modifies` name no arm
    writes, a `carries` name the loop body never writes, and branch arms (or
    a loop's starting value and body) writing or emitting one name at
    different types or Decimal scales.

    Examples
    --------
    ```python
    plan = resolve(pipeline)
    plan.outputs["term_cap"].producer   # "term/by_sector"
    ```
    """
    if not isinstance(ir, IRNode):
        from decikit.pipeline._engine.ir.context import to_ir
        ir = to_ir(ir)
    declared = frozenset(n for node in iter_nodes(ir) if isinstance(node, SequenceNode) for n in node.inputs)
    written = {o.name: o.annotation for n in own_steps(ir) if isinstance(n, CallNode) for o in n.outputs or ()}
    resolver = _Resolver(written, declared, typed_inputs(ir, written))
    scope = _Scope()
    return resolver.finish(resolver.walk(ir, scope), scope)


@dataclass(slots=True)
class _Scope:
    names: dict[str, NodeVersion] = field(default_factory=dict)
    barrier: Call | None = None
    # name -> path of the first node that read it as an input column
    leaf_readers: dict[str, str] = field(default_factory=dict)
    # Inside an `each`: its path, the item's fields read so far, and the names its body uses first by reading them
    item: tuple[str, dict[str, NodeVersion], set[str]] | None = None

    def child(self) -> _Scope:
        return _Scope(dict(self.names), self.barrier, dict(self.leaf_readers), self.item)

    def absorb(self, other: _Scope) -> None:
        for name, reader in other.leaf_readers.items():
            self.leaf_readers.setdefault(name, reader)


class _Resolver:
    def __init__(self, annotations: dict[str, Any], declared: frozenset[str], typed: dict[str, Input]) -> None:
        self.annotations, self.typed, self.declared = annotations, typed, declared
        self.fields: set[int] = set()   # The versions that are an item's own field, which no step wrote.
        self.versions: list[NodeVersion] = []
        self.calls: list[Call] = []
        self.leaves: dict[str, NodeVersion] = {}
        self.inputs: dict[str, Input] = {}
        self.chains: dict[str, list[NodeVersion]] = {}
        self.read: set[int] = set()
        self.passthrough: set[int] = set()
        self.emitted: dict[str, NodeVersion] = {}
        self.drops: list[tuple[str, str]] = []
        # Finished branch/loop path -> the names it passes on, for errors about the ones it hides.
        self.closed: dict[str, str] = {}
        # Input column -> (first typed reader, its type), so every reader agrees on the column's type.
        self.input_types: dict[str, tuple[str, Any]] = {}

    def new(self, name: str, producer: str | None, annotation: Any, chain: bool = True) -> NodeVersion:
        v = NodeVersion(len(self.versions), name, producer, annotation)
        self.versions.append(v)
        if producer is not None and chain:
            self.chains.setdefault(name, []).append(v)
        return v

    def walk(self, node: IRNode, scope: _Scope) -> Resolved:
        if isinstance(node, CallNode):
            return self.call(node, scope)
        if isinstance(node, SequenceNode):
            children = tuple(self.walk(c, scope) for c in node.children_)
            for spec in node.emits:
                self.emit(node.origin.path, spec, scope)
            self.drops += [(node.origin.path, d) for d in node.drops]
            return Sequence(node, children)
        if isinstance(node, BranchNode):
            return self.branch(node, scope)
        if isinstance(node, LoopNode):
            return self.loop(node, scope)
        if isinstance(node, ScatterGatherNode):
            return self.scatter_gather(node, scope)
        raise TypeError(f"can't resolve {type(node).__name__}")

    def call(self, node: CallNode, scope: _Scope) -> Call:
        path = node.origin.path
        _check_item_fields(node, path)
        own = {o.name for o in node.outputs or ()}
        reads = None
        if node.inputs is not None:
            reads = tuple(self.lookup(i.name, scope, path, own, i) for i in node.inputs)
            for i, v in zip(node.inputs, reads):
                if v.producer is None:
                    scope.leaf_readers.setdefault(v.name, path)
                # A row node (a table or tree) takes its inputs as one tuple typed by their writers, so a float
                # where it reads an int is not converted: compiled modes would read the wrong slot.
                elif node.kind == "row" and base_annotation(i.annotation) is int and base_annotation(v.annotation) is float:
                    raise WiringError(
                        f"{path} reads {v.name!r} as int, but {v.producer} writes it as float. Annotate both the "
                        f"same, and convert in the step that needs the other.")
        call = Call(len(self.calls), as_read(node, reads), reads, ())
        self.calls.append(call)
        if node.outputs is None:
            # Unknown lineage: the frame may have rewritten anything, so every
            # later read that isn't produced after it comes from it.
            scope.names.clear()
            scope.barrier = call
        else:
            call.writes = tuple(self.write(o.name, o.annotation, path, scope) for o in node.outputs)
        return call

    def lookup(self, name: str, scope: _Scope, reader: str, own: set[str] = frozenset(), decl: Input | None = None,
               kind: Any = None) -> NodeVersion:
        v = scope.names.get(name)
        if v is None:
            v = scope.names[name] = self.unbound(name, scope, reader, own, decl, kind)
        if v.producer is not None and decl is not None:
            self.same_scale(name, v, decl, reader)
        if v.producer is None and decl is not None:
            self.same_type(name, decl, reader)
            if base_annotation(self.inputs[name].annotation) in (None, Any):
                # An untyped reader (a frame step) came first: the column is described by the first typed one.
                self.inputs[name] = decl
        self.read.add(v.id)
        return v

    def same_scale(self, name: str, v: NodeVersion, decl: Input, reader: str) -> None:
        # A Decimal is stored as its int64 at the writer's scale: a reader taking another scale, or
        # a plain number, would read the wrong digits.
        if base_annotation(decl.annotation) in (None, Any) or decimal_scale(v.annotation) == decimal_scale(decl.annotation):
            return
        raise WiringError(
            f"{reader} reads {name!r} as {_type_name(_kind(decl.annotation))}, but {v.producer} writes it as "
            f"{_type_name(_kind(v.annotation))}. Annotate both the same, and convert in the step that needs the other."
        )

    def same_type(self, name: str, decl: Input, reader: str) -> None:
        # One column arrives as one type, so a reader declaring another would silently get the first's.
        if base_annotation(decl.annotation) in (None, Any):
            return
        # `str`, `Text` and `bytes` are each their own read of one string column.
        t = _kind(decl.annotation)
        t = str if t is bytes else t
        first, ft = self.input_types.setdefault(name, (reader, t))
        if ft != t:
            raise WiringError(
                f"{first} reads input column {name!r} as {_type_name(ft)}, but {reader} reads it as "
                f"{_type_name(t)}; an input column has one type. Annotate both the same, and convert "
                f"in the step that needs the other type."
            )

    def unbound(self, name: str, scope: _Scope, reader: str, own: set[str], decl: Input | None, kind: Any = None) -> NodeVersion:
        annotation = decl.annotation if decl else self.annotations.get(name) if kind in (None, Any) else kind
        if scope.barrier is not None:
            return self.from_barrier(name, scope.barrier, annotation)
        # What a nested `each` reads and writes is in its own items, so this item still has its field of that name.
        if (hidden := self.hidden(name, scope, by_each=scope.item is None)) is not None:
            v, owner = hidden
            raise WiringError(
                f"{reader} reads {name!r}, but the only step writing it, {v.producer}, is inside {owner}, "
                f"so {name!r} is not visible after it. List {name!r} there to pass it on, or rename one of "
                f"them if {reader} means an input column."
            )
        if scope.item is not None:
            return self.item_field(name, annotation, *scope.item[:2])
        # A node's own outputs are no typo: `term_cap_a` may read `term_cap`.
        produced = {n: v for n, v in scope.names.items() if v.producer is not None and n not in own}
        near = None if name in self.declared else suggest(name, produced, TYPO_CUTOFF)
        if near is not None:
            if _is_typo(name, near):
                raise WiringError(
                    f"{reader}: input {name!r} is not produced by any earlier step. Did you mean {near!r} "
                    f"(produced by {produced[near].producer!r})? Rename it, or "
                    f"relabel(reads={{{name!r}: {near!r}}})."
                )
            elif _same_words(name, near):
                warnings.warn(
                    f"{reader}: reading {name!r} as an input column. It looks like {near!r} (produced by "
                    f"{produced[near].producer!r}); if it's a typo, rename it or relabel(reads={{{name!r}: {near!r}}}).",
                    stacklevel=2,
                )
        if name not in self.leaves:
            # ponytail: the first typed reader describes the column (to an untyped one before it too); Calls keep theirs.
            decl = self.typed.get(name, decl) if base_annotation(annotation) in (None, Any) else decl
            self.leaves[name] = self.new(name, None, annotation if decl is None else decl.annotation)
            self.inputs[name] = decl or Input(name, annotation)
            self.passthrough.add(self.leaves[name].id)
        return self.leaves[name]

    def item_field(self, name: str, annotation: Any, path: str, fields: dict[str, NodeVersion]) -> NodeVersion:
        if name not in fields:
            v = fields[name] = self.new(name, path, annotation, chain=False)
            self.fields.add(v.id)
            # The item had it before any step of the body wrote the name.
            chain = self.chains.setdefault(name, [])
            chain.insert(sum(not w.producer.startswith(path + "/") for w in chain), v)
        return fields[name]

    def from_barrier(self, name: str, barrier: Call, annotation: Any) -> NodeVersion:
        for v in barrier.writes:
            if v.name == name:
                return v
        v = self.new(name, barrier.node.origin.path, annotation)
        barrier.writes += (v,)
        self.passthrough.add(v.id)
        return v

    def write(self, name: str, annotation: Any, writer: str, scope: _Scope) -> NodeVersion:
        old = scope.names.get(name)
        reader = scope.leaf_readers.get(name)
        if (old is None or old.producer is None) and reader not in (None, writer):
            raise WiringError(
                f"{reader} reads {name!r} as an input column, but {writer}, which runs later, writes "
                f"{name!r}. Order is execution order: {reader} saw the input column, while anything after "
                f"{writer} sees {writer}'s value. Move {writer} before {reader}, or rename one of the two."
            )
        v = scope.names[name] = self.new(name, writer, annotation)
        return v

    def hidden(self, name: str, scope: _Scope, by_each: bool = True) -> tuple[NodeVersion, str] | None:
        """The last version of `name`, if it was written inside a finished branch, loop or `each`, and which one."""
        if scope.item is not None and name in scope.item[2]:
            return None   # The item's own value, read before any step wrote the name, is still in sight.
        # Only the last: an earlier one may have been passed on, into a sibling arm's scope say.
        for v in reversed(self.chains.get(name, ())):
            owners = [p for p in self.closed if v.producer.startswith(p + "/")]
            owner = self.closed[max(owners, key=len)] if owners else ""
            if by_each or not (owner.startswith("each ") or v.id in self.fields):
                return (v, owner) if owners else None
        return None

    def final(self, name: str, inner: _Scope, owner: str) -> NodeVersion | None:
        """The version of `name` that nodes under `owner` left in `inner`, or `None` if they left it alone."""
        prefix = owner + "/"
        v = inner.names.get(name)
        if v is None and inner.barrier is not None and inner.barrier.node.origin.path.startswith(prefix):
            v = self.from_barrier(name, inner.barrier, self.annotations.get(name))
        return v if v is not None and v.producer is not None and v.producer.startswith(prefix) else None

    def branch(self, node: BranchNode, scope: _Scope) -> Branch:
        path = node.origin.path
        # The condition's own output is only for routing, not visible after the branch.
        cond = scope.child()
        condition = self.call(node.condition, cond)
        arm_scopes = [cond.child() for _ in node.arms]
        outer, emits, arms, merges = self.emitted, [{} for _ in node.arms], [], []
        for arm, s, self.emitted in zip(node.arms, arm_scopes, emits):
            arms.append(self.walk(arm, s))
        self.emitted = outer
        for name, kept in zip(node.modifies, node.prior or node.modifies):
            finals = tuple(self.final(name, s, path) for s in arm_scopes)
            written = [v for v in finals if v is not None]
            if not written:
                raise WiringError(f"branch {path}: modifies {name!r}, but no arm writes it")
            # A column the branch keeps has the type its arms write, also where a relabel gives it another name.
            kind = next((v.annotation for v in written if v.annotation not in (None, Any)), None)
            self.annotations.setdefault(kept, self.annotations.get(name))
            prior = self.lookup(kept, cond, path, kind=kind) if None in finals else None
            _same_kind(f"branch {path}: the arms", name, (*written, *([prior] if prior else ())))
            merges.append(Merge(self.new(name, path, written[0].annotation), prior, finals))
        for s in (cond, *arm_scopes):
            scope.absorb(s)
        self.closed[path] = f"branch {path}, which passes on only modifies={list(node.modifies)}"
        for m in merges:
            scope.names[m.version.name] = m.version
        for key in dict.fromkeys(k for e in emits for k in e):
            sources = tuple(e.get(key) for e in emits)
            versions = list(dict.fromkeys(v for v in sources if v is not None))
            if len(versions) > 1 and key not in node.modifies:
                name, kind = key.partition("@")[0], versions[0].annotation
                _same_kind(f"branch {path}: the arms", name, versions)
                # Each row outputs its own arm's version, or, where its arm emits none, one nothing writes: null.
                null = self.new(name, path, kind, chain=False) if None in sources else None
                versions.append(self.new(name, path, kind, chain=False))
                merges.append(Merge(versions[-1], null, sources))
            outer[key] = versions[-1]
        return Branch(node, condition, tuple(arms), tuple(merges))

    def loop(self, node: LoopNode, scope: _Scope) -> Loop:
        path = node.origin.path
        for start, c in zip(node.initial, node.carries):
            # A relabelled start is the carry under another name, so an input column of that name has its type.
            self.annotations.setdefault(start, self.annotations.get(c))
        initials = [self.lookup(start, scope, path, kind=start_type(node, c, scope.item is not None))
                    for start, c in zip(node.initial or node.carries, node.carries)]
        carried = [self.new(c, path, v.annotation or self.annotations.get(c)) for c, v in zip(node.carries, initials)]
        inner = scope.child()
        inner.names.update(zip(node.carries, carried))
        cond = inner.child()
        condition = self.call(node.condition, cond)
        inner.absorb(cond)
        body = self.walk(node.body, inner)
        carries = []
        for c, initial, v in zip(node.carries, initials, carried):
            last = self.final(c, inner, path)
            if last is None:
                raise WiringError(f"loop {path}: carries {c!r}, but the body never writes it")
            _same_kind(f"loop {path}: the starting value and the body", c, (initial, last))
            carries.append(Carry(v, initial, last))
            # What the loop hands on comes after its body's versions, as a branch's merge follows its arms'.
            self.chains[c].remove(v)
            self.chains[c].append(v)
        scope.absorb(inner)
        self.closed[path] = f"loop {path}, which passes on only carries={list(node.carries)}"
        # Reads inside the loop don't consume the value the loop hands on.
        self.read -= {v.id for v in carried}
        scope.names.update(zip(node.carries, carried))
        return Loop(node, condition, body, tuple(carries))

    def scatter_gather(self, node: ScatterGatherNode, scope: _Scope) -> ScatterGather:
        path = node.origin.path
        column = self.lookup(node.column, scope, path, {node.output}, Input(node.column, list[dict]))
        # The body is wired as a pipeline of its own, on one item: a name it has not written yet is a field, which the
        # runner fills from the element. No pipeline input or outer step is in sight, and none declares a field's type.
        fields: dict[str, NodeVersion] = {}
        inner = _Scope(item=(path, fields, read_first(node.each)))
        outer, self.emitted, self.closed, self.annotations = (self.emitted, self.closed, self.annotations), {}, {}, {}
        body = self.walk(node.each, inner)
        self.emitted, self.closed, self.annotations = outer
        new_fields = tuple(v for v in inner.names.values()
                           if v.producer is not None and v.producer.startswith(path + "/"))
        out = self.write(node.output, list[dict], path, scope)
        self.closed[path] = f"each {path}, which passes on only its gathered output"
        accumulate = self.call(node.accumulate, scope) if node.accumulate is not None else None
        return ScatterGather(node, column, body, tuple(fields.items()), new_fields, out, accumulate)

    def emit(self, where: str, spec: str, scope: _Scope) -> None:
        label = where or "<root>"
        name, at, producer = spec.partition("@")
        if not at:
            v = scope.names.get(name)
            if v is None and scope.barrier is not None:
                v = self.from_barrier(name, scope.barrier, self.annotations.get(name))
            if v is None:
                if (hidden := self.hidden(name, scope)) is not None:
                    raise WiringError(
                        f"{label}: emit({spec!r}): {name!r} is only written inside {hidden[1]}. "
                        f"Emit that version as '{name}@{hidden[0].producer}', or list {name!r} there to pass it on."
                    )
                if not (scope.item and name in self.chains) and (near := hint(name, [*scope.names, *self.chains])):
                    raise WiringError(
                        f"{label}: emit({spec!r}): no step produces {name!r}.{near} (Input columns pass through "
                        "to the output without an emit.)"
                    )
                if scope.item:
                    return   # The gathered item keeps its own fields.
                # An input column nothing reads: it passes through, and emitting it makes it required.
                v = self.unbound(name, scope, label, frozenset(), None)
            # A name an arm emitted after `v` keeps that version, as `finish` gives a later write precedence.
            self.emitted[name] = max(v, self.emitted.get(name, v), key=lambda x: x.id)
            return
        prefix = f"{where}/" if where else ""
        mine = [v for v in self.chains.get(name, ()) if f"{v.producer}/".startswith(prefix)]
        if not mine:
            raise WiringError(
                f"{label}: emit({spec!r}): no step {'under ' + label + ' ' if where else ''}produces {name!r}."
                f"{hint(name, self.chains)}"
            )
        relative = [v.producer[len(prefix):] for v in mine]
        if producer == "*":
            self.emitted.update((f"{name}@{r}", v) for r, v in zip(relative, mine))
            return
        # A path relative to this flow, or absolute as in step_map and run reports.
        for paths in (relative, [v.producer for v in mine]):
            if producer in paths:
                self.emitted[spec] = mine[paths.index(producer)]
                return
        raise WiringError(
            f"{label}: emit({spec!r}): {name!r} is never produced by {producer!r}. "
            f"Producers, in order: {relative}.{hint(producer, [*relative, *(v.producer for v in mine)])}"
        )

    def finish(self, root: Resolved, scope: _Scope) -> Plan:
        # Input columns read only inside a branch or loop still pass through.
        outputs = dict(self.leaves)
        outputs.update(
            (name, v) for name, v in scope.names.items()
            if name in self.leaves or v.id in self.passthrough or v.id not in self.read
        )
        for n, v in self.emitted.items():
            # A bare emit gives way to a later write of the name, not to an earlier one a branch or loop hid it from.
            final = None if "@" in n else scope.names.get(n)
            outputs[n] = final if final is not None and final.id > v.id else v
        for where, name in self.drops:
            if name in outputs:
                continue
            if name in self.chains:
                raise WiringError(
                    f"{where or '<root>'}: drop({name!r}): {name!r} is an internal value, not an input "
                    "column, a final value or an emitted one, so there is nothing in the output to drop."
                )
            near = suggest(name, [*outputs, *self.chains], TYPO_CUTOFF) if scope.barrier is None else None
            if near is not None:
                raise WiringError(f"{where or '<root>'}: drop({name!r}): no such value. Did you mean {near!r}?")
        drops = tuple(dict.fromkeys(name for _, name in self.drops))
        for name in drops:
            outputs.pop(name, None)
        return Plan(
            root, tuple(self.calls), tuple(self.versions), tuple(self.inputs.values()), outputs, drops,
            {name: tuple(chain) for name, chain in self.chains.items()},
            tuple(n for n, v in self.emitted.items() if v.producer is None and v.id not in self.read and n in outputs),
        )


def _check_item_fields(node: CallNode, path: str) -> None:
    # A field that is itself a list or struct is nested data, which neither `Columnar[Item]` nor
    # `Struct[Item]` can hold. Refuse it at declaration time and point at the Python spelling, which
    # falls back safely, rather than failing later when the column is built.
    for inp in node.inputs or ():
        item = columnar_item(inp.annotation)
        if item is not None:
            _reject_nested(path, inp.name, "Columnar", item, "list[dict]")
            continue
        item = struct_item(inp.annotation)
        if item is not None:
            _reject_nested(path, inp.name, "Struct", item, "dict")


def _reject_nested(path: str, name: str, kind: str, item: Any, plain: str) -> None:
    for field, t in item_schema(item):
        if _nested(t):
            raise TypeError(
                f"{path}: input {name!r} is {kind}[Item], but Item field {field!r} is {t}; a field that is "
                f"itself a list or struct is nested data, which {kind}[Item] cannot hold. Annotate "
                f"{name!r} as {plain} instead (it runs in Python; accept with @allow_fallback)."
            )


def _nested(t: Any) -> bool:
    base = base_annotation(t)
    return ((get_origin(base) or base) in (list, dict, set, tuple, frozenset) or columnar_item(base) is not None
            or struct_item(base) is not None or is_typeddict(base))


def _is_typo(name: str, near: str) -> bool:
    # Within two edits, unless only digits differ (`applicant2_income` next to `applicant1_income`).
    ops = difflib.SequenceMatcher(None, name, near).get_opcodes()
    edits = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")
    return edits <= 2 and re.sub(r"\d", "", name) != re.sub(r"\d", "", near)


def _same_words(name: str, near: str) -> bool:
    # A column with a word more or fewer, or a different unrelated word (`gross`/`net`), is another column, not a misspelling.
    a, b = name.split("_"), near.split("_")
    return len(a) == len(b) and all(difflib.SequenceMatcher(None, x, y).ratio() >= 0.35 for x, y in zip(a, b) if x != y)


def _same_kind(where: str, name: str, versions: tuple[NodeVersion, ...]) -> None:
    # One column holds rows (or iterations) from each of these versions, so they must agree on its type and a
    # Decimal's scale (it is stored as an int64 at the writer's scale).
    kinds = {v.producer: _kind(v.annotation) for v in versions if v.annotation not in (None, Any)}
    if len(set(kinds.values())) > 1:
        raise WiringError(f"{where} disagree on the type of {name!r}: "
                          + ", ".join(f"{p or 'the input column'} writes {_type_name(t)}" for p, t in kinds.items()))


def _kind(annotation: Any) -> Any:
    info = decimal_info(annotation)
    return (base_annotation(annotation), info.scale) if info else base_annotation(annotation)


def _type_name(t: Any) -> str:
    if isinstance(t, tuple):
        return f"{t[0].__name__} at scale {t[1]}"
    return getattr(t, "__name__", repr(t)) + (f"[{', '.join(map(_type_name, get_args(t)))}]" if get_args(t) else "")
