from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Collection, Iterator, Union, get_args

from decikit.pipeline._engine.ir.decls import Input, base_annotation
from decikit.pipeline._engine.codec import Codec, codec_for
from decikit.pipeline._engine.types import decimal_info, is_decimal
from decikit.pipeline._engine.ir.nodes import BranchNode, CallNode, IRNode, LoopNode, SequenceNode, ScatterGatherNode
from decikit.exceptions import WiringError


@dataclass(frozen=True, slots=True, eq=False)
class NodeVersion:
    """One written value of a name: the state a runner stores and a reader reads.

    Parameters
    ----------
    id : int
        position in `Plan.versions`; stable for one IR, never derived from paths.
    producer : str | None
        origin path of the node that wrote it; `None` for a pipeline
        input column. A branch's merged value is produced by the branch, a
        loop's carried value by the loop, a name read after an
        unknown-lineage frame step by that frame step.

    Examples
    --------
    ```python
    NodeVersion(3, "term_cap", "term/cap_by_income", float)
    ```
    """

    id: int
    name: str
    producer: str | None
    annotation: Any = None


@dataclass(slots=True, eq=False)
class Call:
    """A `CallNode` with its id and the versions it reads and writes.

    `reads[i]` feeds `node.inputs[i]` and `writes[i]` receives `node.outputs[i]`.
    `reads` is `None` when the node reads the whole frame (a frame step of
    unknown inputs). For a frame step of unknown outputs (a barrier), `writes`
    lists the names later nodes read from it; the runner checks each is a
    column of the frame it returns.
    """

    id: int
    node: CallNode
    reads: tuple[NodeVersion, ...] | None
    writes: tuple[NodeVersion, ...]
    # The codecs of the inputs, params and outputs, each in declaration order.
    codecs: tuple[tuple[Codec, ...], tuple[Codec, ...], tuple[Codec, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        node = self.node
        self.codecs = tuple(tuple(codec_for(d.annotation) for d in decls or ())
                            for decls in (node.inputs, node.params, node.outputs))


def as_read(node: CallNode, reads: tuple[NodeVersion, ...] | None) -> CallNode:
    # A Decimal is stored as its int64, so a step argument with no type that reads one is declared as that
    # Decimal: the step gets the amount, not 10**scale times it.
    if node.kind != "scalar" or not reads:
        return node
    inputs = tuple(replace(i, annotation=v.annotation) if base_annotation(i.annotation) is Any
                   and is_decimal(v.annotation) else i for i, v in zip(node.inputs, reads))
    return node if inputs == node.inputs else replace(node, inputs=inputs)


def typed_inputs(ir: IRNode, written: Collection[str]) -> dict[str, Input]:
    # Each input column's first typed reader, in written order: the column has its type, so an untyped reader
    # before it reads that type too. Of a name some step also writes, only a Decimal reader that gets the column
    # counts: the column is then loaded as int64s, which an untyped version would pass for amounts. An `each`
    # body reads its item's fields.
    found: dict[str, Input] = {}

    def visit(n: IRNode, made: frozenset[str]) -> frozenset[str]:
        # `made`: the names a reader in `n` gets from an earlier step, not from the column. Returns those after `n`.
        if isinstance(n, CallNode):
            for i in n.inputs or ():
                if base_annotation(i.annotation) not in (None, Any) and (
                        i.name not in written or (is_decimal(i.annotation) and i.name not in made)):
                    found.setdefault(i.name, i)
            return made.union(written if n.outputs is None else (o.name for o in n.outputs))
        if isinstance(n, SequenceNode):
            for child in n.children_:
                made = visit(child, made)
            return made
        if isinstance(n, ScatterGatherNode):
            made = made | {n.output}
            return made if n.accumulate is None else visit(n.accumulate, made)
        if isinstance(n, LoopNode):
            made = made.union(n.carries)
            visit(n.condition, made)
            visit(n.body, made)
            return made
        inner = visit(n.condition, made)
        for arm in n.arms:
            visit(arm, inner)
        return made.union(n.modifies)

    visit(ir, frozenset())
    return found


def carried_type(start: Any, body: IRNode, name: str) -> Any:
    # A carry has its starting value's type. When that declares none, a Decimal the body leaves in `name` types it:
    # the body's int64s would otherwise be taken for amounts.
    left = _left(body, name, []) if base_annotation(start) in (None, Any) else []
    return next(filter(is_decimal, left), start)


def _left(node: IRNode, name: str, before: list[Any]) -> list[Any]:
    # The types `name` may have after `node`, given those it may have before it.
    if isinstance(node, SequenceNode):
        for child in node.children_:
            before = _left(child, name, before)
    elif isinstance(node, BranchNode) and name in node.modifies:
        return [t for arm in node.arms for t in _left(arm, name, before)]
    elif isinstance(node, LoopNode) and name in node.carries:
        return before + _left(node.body, name, before)
    elif isinstance(node, CallNode):
        return [o.annotation for o in node.outputs or () if o.name == name] or before
    return before


def common_type(where: str, name: str, versions: tuple[NodeVersion, ...]) -> Any:
    # One column holds rows (or iterations) from each of these versions, so they must agree on its type and a
    # Decimal's scale (it is stored as an int64 at the writer's scale). A Decimal types the values nothing declares.
    kinds = {v.producer: kind_of(v.annotation) for v in versions if v.annotation not in (None, Any)}
    if len(set(kinds.values())) > 1:
        raise WiringError(f"{where} disagree on the type of {name!r}: "
                          + ", ".join(f"{p or 'the input column'} writes {type_name(t)}" for p, t in kinds.items()))
    return next((v.annotation for v in versions if is_decimal(v.annotation)), versions[0].annotation)


def kind_of(annotation: Any) -> Any:
    info = decimal_info(annotation)
    return (base_annotation(annotation), info.scale) if info else base_annotation(annotation)


def type_name(t: Any) -> str:
    if isinstance(t, tuple):
        return f"{t[0].__name__} at scale {t[1]}"
    return getattr(t, "__name__", repr(t)) + (f"[{', '.join(map(type_name, get_args(t)))}]" if get_args(t) else "")


@dataclass(frozen=True, slots=True, eq=False)
class Sequence:
    """A `SequenceNode` whose children are resolved, in execution order."""

    node: SequenceNode
    children: tuple[Resolved, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Merge:
    """How a branch combines one `modifies` name, or one name its arms emit in different versions.

    On each row, `version` takes the value of the taken arm's `arms[k]`, or
    `prior` when that arm leaves the name alone (`arms[k] is None`). `prior`
    is `None` only when every arm writes the name. For an emitted name it is
    a version nothing writes (null), and neither it nor `version` is in `chains`.
    """

    version: NodeVersion
    prior: NodeVersion | None
    arms: tuple[NodeVersion | None, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Branch:
    """A `BranchNode` resolved: its condition, its arms, one `Merge` per `modifies` name, then any emitted ones."""

    node: BranchNode
    condition: Call
    arms: tuple[Resolved, ...]
    merges: tuple[Merge, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Carry:
    """One `carries` name of a loop.

    `version` starts as `initial`, is what the condition and body read in
    each iteration, is set from `last` at the end of each iteration, and is
    what nodes after the loop read.
    """

    version: NodeVersion
    initial: NodeVersion
    last: NodeVersion


@dataclass(frozen=True, slots=True, eq=False)
class Loop:
    """A `LoopNode` resolved: its condition, body and carries."""

    node: LoopNode
    condition: Call
    body: Resolved
    carries: tuple[Carry, ...]

@dataclass(frozen=True, slots=True, eq=False)
class ScatterGather:
    """A `ScatterGatherNode` resolved: the list column read, the body, the item fields and the output.

    `fields` pairs each item-field name the body reads with a synthetic version
    (produced by the node), `new_fields` the versions the body writes to be
    gathered, and `out` the version the node hands on.
    """

    node: ScatterGatherNode
    column: NodeVersion
    body: Resolved
    fields: tuple[tuple[str, NodeVersion], ...]
    new_fields: tuple[NodeVersion, ...]
    out: NodeVersion
    accumulate: Call | None


Resolved = Union[Call, Sequence, Branch, Loop, ScatterGather]


def children(r: Resolved) -> tuple[Resolved, ...]:
    """The resolved nodes directly under `r`, in execution order."""
    if isinstance(r, Sequence):
        return r.children
    if isinstance(r, Branch):
        return (r.condition, *r.arms)
    if isinstance(r, Loop):
        return (r.condition, r.body)
    if isinstance(r, ScatterGather):
        return (r.body,) if r.accumulate is None else (r.body, r.accumulate)
    return ()


def walk(r: Resolved) -> Iterator[Resolved]:
    """`r` and every resolved node under it, parents first."""
    yield r
    for c in children(r):
        yield from walk(c)


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """An IR with every name bound to a version: what runners and the compiler execute.

    Parameters
    ----------
    root : Resolved
        the resolved tree, same shape as the IR.
    calls : tuple[Call, ...]
        every `Call` in execution order (a condition before its arms);
        `calls[i].id == i`.
    versions : tuple[NodeVersion, ...]
        every `NodeVersion`; `versions[i].id == i`.
    inputs : tuple[Input, ...]
        the pipeline input columns, as declared by their first typed reader.
        Their versions are the ones with `producer is None`.
    outputs : dict[str, NodeVersion]
        output column name -> version: input columns, values nothing
        reads, and emitted values (`"term_cap@term/cap_by_income"` for a
        qualified emit). Frame columns no node reads pass through too,
        unless dropped.
    drops : tuple[str, ...]
        names to leave out of the output, frame columns included.
    chains : dict[str, tuple[NodeVersion, ...]]
        every produced version of each name, in production order.
    emitted_inputs : tuple[str, ...]
        input columns no node reads that an emit names; the data must have them.

    Examples
    --------
    ```python
    plan = resolve(pipeline)
    [v.producer for v in plan.chains["term_cap"]]
    ```
    """

    root: Resolved
    calls: tuple[Call, ...]
    versions: tuple[NodeVersion, ...]
    inputs: tuple[Input, ...]
    outputs: dict[str, NodeVersion]
    drops: tuple[str, ...]
    chains: dict[str, tuple[NodeVersion, ...]]
    emitted_inputs: tuple[str, ...] = ()
