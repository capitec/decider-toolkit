from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal

from decikit.pipeline._engine.ir.decls import Input, Output, ParamDecl
from decikit.pipeline._engine.ir.origin import Origin
from decikit.pipeline._engine.params.models import merge_params
from decikit.exceptions import IRError


class IRNode(ABC):
    """A node of the IR: one of `CallNode`, `SequenceNode`, `BranchNode`, `LoopNode`.

    Every node carries its `origin`; `children()` lists the nodes it runs.
    """

    __slots__ = ()
    origin: Origin

    @abstractmethod
    def children(self) -> tuple[IRNode, ...]: ...

    @abstractmethod
    def interface(self) -> tuple[set[str], set[str]]:
        """The names this node reads from outside and the names it writes.

        A branch writes only its `modifies`, a loop only its `carries` and an
        `each` reads its list column and writes its output (its child's names
        are the element's fields, not the pipeline's); a frame step of unknown
        lineage reads and writes nothing known.

        Examples
        --------
        ```python
        reads, writes = to_ir(affordability).interface()
        # ({"net_income", "expenses", "instalment"}, {"disposable_income", "ratio", "affordable"})
        ```
        """


def _in_order(nodes: tuple[IRNode, ...]) -> tuple[set[str], set[str]]:
    """The interface of `nodes` run one after another: a read of an earlier write is internal."""
    reads: set[str] = set()
    writes: set[str] = set()
    for node in nodes:
        r, w = node.interface()
        reads |= r - writes
        writes |= w
    return reads, writes


@dataclass(frozen=True, slots=True, eq=False)
class CallNode(IRNode):
    """Calls one function.

    - `scalar`: `fn(**{i.arg: value for i in inputs}, **dict(consts), **params)`,
      per row. Inputs go by argument name (`Input.arg`), so a relabelled input
      still reaches its argument, keyword-only arguments included.
    - `row`: `fn(row, params, consts)`, all three tuples in declared order
      (`consts` holds the values only); returns a tuple of outputs.
      `reference(row, params, consts, visit)` is its plain-Python twin.
    - `frame`: `fn(df) -> df`. `inputs`/`outputs` of `None` mean unknown
      lineage: names read after it are checked at run time.

    `params` holds one declaration per param name. Several of one name are
    merged, a scalar call passing the one value to each argument they feed;
    ones that disagree (two defaults, a local and a shared param) are an error.

    `consts` are named literal arguments, such as a config's inline
    `Value[T]`. Like params they arrive as arguments at run time, never baked
    into compiled code, so changing one never recompiles.

    Examples
    --------
    ```python
    CallNode(origin, "scalar", ratio, (Input("income", float),), (Output("ratio", float),), ())
    CallNode(origin, "row", kernel, inputs, outputs, (), consts=(("threshold", 0.5),))
    ```
    """

    origin: Origin
    kind: Literal["scalar", "row", "frame"]
    fn: Callable
    inputs: tuple[Input, ...] | None
    outputs: tuple[Output, ...] | None
    params: tuple[ParamDecl, ...]
    reference: Callable | None = None
    nogil: bool = False
    consts: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        # `to_ir` refuses params that are not all `ParamDecl`s.
        if len(self.params) < 2 or not all(isinstance(d, ParamDecl) for d in self.params):
            return
        path = getattr(self.origin, "path", None)
        params = merge_params(self.params, path)
        if self.kind == "row" and len(params) < len(self.params):
            raise IRError(f"{path}: a row function reads its params by position, so declare each once; "
                          f"got {[d.name for d in self.params]}")
        object.__setattr__(self, "params", params)

    def children(self) -> tuple[IRNode, ...]:
        return ()

    def interface(self) -> tuple[set[str], set[str]]:
        return {i.name for i in self.inputs or ()}, {o.name for o in self.outputs or ()}


@dataclass(frozen=True, slots=True, eq=False)
class SequenceNode(IRNode):
    """Runs its children in order. `emits`/`drops` are `name` or `name@path` specs."""

    origin: Origin
    children_: tuple[IRNode, ...]
    emits: tuple[str, ...] = ()
    drops: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()

    def children(self) -> tuple[IRNode, ...]:
        return self.children_

    def interface(self) -> tuple[set[str], set[str]]:
        return _in_order(self.children_)


@dataclass(frozen=True, slots=True, eq=False)
class BranchNode(IRNode):
    """Runs the arm `condition` picks per row: a bool picks arm 0 (true) or 1, an int picks by index.

    `null_arm` is the arm a null condition picks; None makes a null an error.
    A row whose arm leaves a `modifies` name alone keeps the value of its
    `prior` name, which a relabel may make differ; empty means `modifies`.
    """

    origin: Origin
    condition: CallNode
    arms: tuple[IRNode, ...]
    modifies: tuple[str, ...]
    null_arm: int | None = None
    prior: tuple[str, ...] = ()

    def children(self) -> tuple[IRNode, ...]:
        return (self.condition, *self.arms)

    def interface(self) -> tuple[set[str], set[str]]:
        reads, cond_writes = self.condition.interface()
        for arm in self.arms:
            reads |= arm.interface()[0] - cond_writes
        return reads, set(self.modifies)


@dataclass(frozen=True, slots=True, eq=False)
class LoopNode(IRNode):
    """Runs `body` while `condition` holds, at most `max_iterations` times, carrying `carries`.

    Each carry starts from the value of its `initial` name, which a relabel may
    make differ from the carry's; empty means the carries' own names.
    """

    origin: Origin
    condition: CallNode
    body: IRNode
    carries: tuple[str, ...]
    max_iterations: int
    initial: tuple[str, ...] = ()

    def children(self) -> tuple[IRNode, ...]:
        return (self.condition, self.body)

    def interface(self) -> tuple[set[str], set[str]]:
        reads, _ = _in_order(self.children())
        return (reads - set(self.carries)) | set(self.initial or self.carries), set(self.carries)

@dataclass(frozen=True, slots=True, eq=False)
class ScatterGatherNode(IRNode):
    """Runs `each` over every element of the list column `column`, writing the gathered result back.

    `each` reads the element's fields and writes new ones; without `accumulate`
    the enriched elements are gathered back into a list written to `output`,
    with `accumulate` the elements are folded `(acc, element) -> acc` instead.
    `params` holds the child's params hoisted to this node's path, and `hoist`
    maps each `(arg, child path, param name)` so the runner can forward them.
    """

    origin: Origin
    column: str
    each: IRNode
    accumulate: CallNode | None
    output: str
    params: tuple[ParamDecl, ...] = ()
    hoist: tuple[tuple[str, str], ...] = ()  # (param name, child path) so the runner forwards hoisted params

    def children(self) -> tuple[IRNode, ...]:
        return (self.each,) if self.accumulate is None else (self.each, self.accumulate)

    def interface(self) -> tuple[set[str], set[str]]:
        return {self.column}, {self.output}


def iter_nodes(node: IRNode) -> Iterator[IRNode]:
    """Every node of an IR tree, parents before children.

    Examples
    --------
    ```python
    paths = [n.origin.path for n in iter_nodes(ir)]
    ```
    """
    yield node
    for child in node.children():
        yield from iter_nodes(child)
