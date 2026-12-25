"""A pipeline as plain data. `str(node)` is the decikit code that builds it, so what runs is what a failure prints."""
import inspect
from typing import Any, NamedTuple


class Call(NamedTuple):
    name: str
    fn: Any                   # a function, or a frame step
    reads: dict[str, str]     # argument -> the name it reads
    out: str

    @property
    def frame(self) -> bool:
        return not inspect.isfunction(self.fn)

    def __str__(self) -> str:
        if self.frame:
            return f"{self.fn.name}.named({self.name!r}).relabel(reads={self.reads}, writes={{'out': {self.out!r}}})"
        reads = f".relabel(reads={self.reads})" if self.reads else ""
        return f"step({self.fn.__name__}, name={self.name!r}, output={self.out!r}){reads}"


class Flow(NamedTuple):
    name: str
    nodes: tuple
    emits: tuple[str, ...] = ()
    drops: tuple[str, ...] = ()
    reads: dict[str, str] = {}
    writes: dict[str, str] = {}

    def __str__(self) -> str:
        text = f"flow({', '.join(map(str, self.nodes))}, name={self.name!r})"
        text += f".emit(*{self.emits})" if self.emits else ""
        text += f".drop(*{self.drops})" if self.drops else ""
        return text + (f".relabel(reads={self.reads}, writes={self.writes})" if self.reads or self.writes else "")


class Branch(NamedTuple):
    name: str
    condition: Call | str     # a step, or the column to test
    arms: tuple[Flow, ...]
    modifies: tuple[str, ...]
    null_handling: str = "error"

    def __str__(self) -> str:
        test = repr(self.condition) if isinstance(self.condition, str) else self.condition
        return (f"branch({test}, {', '.join(map(str, self.arms))}, modifies={list(self.modifies)}, "
                f"name={self.name!r}, null_handling={self.null_handling!r})")


class Loop(NamedTuple):
    name: str
    condition: Call
    body: Flow
    carries: tuple[str, ...]
    most: int

    def __str__(self) -> str:
        return (f"loop({self.condition}, {self.body}, carries={list(self.carries)}, max_iterations={self.most}, "
                f"name={self.name!r})")


class Each(NamedTuple):
    name: str
    column: str
    body: Flow
    out: str

    def __str__(self) -> str:
        return f"each({self.column!r}, {self.body}, name={self.name!r}, output={self.out!r})"


def inside(node: Any) -> tuple:
    """The nodes directly under `node`, a branch's or loop's condition included."""
    match node:
        case Flow():
            return node.nodes
        case Branch():
            return (node.condition, *node.arms) if isinstance(node.condition, Call) else node.arms
        case Loop():
            return node.condition, node.body
        case Each():
            return (node.body,)
    return ()


def everything(node: Any, items: bool = True) -> list:
    """`node` and all nodes under it, in written order; `items=False` leaves out what is inside an each."""
    below = () if isinstance(node, Each) and not items else inside(node)
    return [node, *(n for child in below for n in everything(child, items))]


def hands_on(node: Any) -> set[str]:
    """The names `node` hands on to what follows it."""
    match node:
        case Call() | Each():
            return {node.out}
        case Flow():
            return {node.writes.get(n, n) for child in node.nodes for n in hands_on(child)}
        case Branch():
            return set(node.modifies)
    return set(node.carries)
