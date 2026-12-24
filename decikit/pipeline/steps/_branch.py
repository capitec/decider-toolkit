from __future__ import annotations

from abc import ABCMeta
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence, get_args, get_origin

from decikit._utils.function_dispatch import alternatives, unwrap
from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.ir.nodes import BranchNode, CallNode
from decikit.exceptions import IRError, WiringError
from decikit.pipeline.steps._base import DataclassStep, Step, as_step
from decikit.pipeline.steps._function import step
from decikit.pipeline.steps._sequential import SequentialStep

if TYPE_CHECKING:
    from decikit.pipeline._engine.ir.context import IRContext


def condition_node(ctx: IRContext, condition: Step, where: str) -> CallNode:
    """Build a condition's IR, which must be one call producing one value."""
    node = ctx.build(condition)
    if not isinstance(node, CallNode) or len(node.outputs or ()) != 1:
        raise IRError(f"{where}: the condition must be one function step producing one value")
    return node


def _may_be_bool(annotation: Any) -> bool:
    annotation = unwrap(annotation)
    if (options := alternatives(annotation)) is not None:
        return any(map(_may_be_bool, options))
    if get_origin(annotation) is Literal:
        return any(isinstance(value, bool) for value in get_args(annotation))
    base = base_annotation(annotation)
    # An abstract type (`numbers.Integral`, a Protocol) holds a bool as readily as an int.
    return base in (Any, object, bool) or isinstance(get_origin(base) or base, ABCMeta)


def _column_condition(name: str, nullable: bool = False) -> Step:
    """A bare column name as a condition: an identity step reading that bool column.

    `nullable` passes a null on for the caller to route; without it a null is a missing input.
    """

    def identity(value: bool) -> bool:
        return value

    def nullable_identity(value: bool | None) -> bool | None:
        return value

    return step(nullable_identity if nullable else identity, name=name, output=name).relabel(reads={"value": name})


@dataclass(frozen=True, slots=True, eq=False)
class BranchStep(DataclassStep):
    """Runs one of its arms per row, chosen by a condition. Build one with `branch()`."""

    __module__ = "decikit.pipeline.steps"
    kind = "branch"

    condition: Step
    arms: tuple[Step, ...]
    modifies: tuple[str, ...]
    implicit_else: bool = False
    null_handling: str = "error"

    def to_ir(self, ctx: IRContext) -> BranchNode:
        inner = ctx.child(self.name)
        condition = condition_node(inner, self.condition, f"branch {self.name!r}")
        annotation = condition.outputs[0].annotation
        if base_annotation(annotation) is bool:
            if len(self.arms) != 2:
                raise WiringError(f"branch {self.name!r}: a bool condition takes 2 arms, got {len(self.arms)}")
        # A frame step's column has a dtype of its own; a call's undeclared True is stored as the number 1.
        elif condition.kind != "frame" and _may_be_bool(annotation):
            raise WiringError(f"branch {self.name!r}: condition {self.condition.name!r} does not say whether it "
                              "returns a bool or an arm index: declare it `-> bool` (True runs the first arm) or "
                              "`-> int` (0 runs the first arm)")
        elif self.implicit_else:
            raise WiringError(f"branch {self.name!r}: a single arm needs a bool condition, not int")
        null_arm = None if self.null_handling == "error" else self._null_arm()
        return BranchNode(ctx.origin(self), condition, tuple(inner.build(a) for a in self.arms), self.modifies, null_arm)

    def _null_arm(self) -> int:
        if self.null_handling == "otherwise":
            return len(self.arms) - 1
        return [a.name for a in self.arms].index(self.null_handling)


def branch(condition: Any, *arms: Any, modifies: Sequence[str], name: str, id: str | None = None,
           null_handling: str = "error", suppress_checks: Sequence[str] = ()) -> BranchStep:
    """Run one arm per row: a bool condition picks the first arm (true) or the second; an int picks by index.

    A bool condition sends `True` to arm 0, while an int picks arm `i`, so
    switching a flag from bool to 0/1 swaps the arms. The condition's return
    annotation says which it is, so a condition function without one is
    refused. An arm may be one step or a flow of several; the arms of one
    branch must agree on the type of each name they modify, and a name an arm
    leaves alone must still match its earlier type. A single arm is allowed
    for a bool condition: the false rows run nothing and keep their earlier
    `modifies` values, or null when there is none, so a later step reading it
    needs `missing_as`.

    A bare column name is a condition too: `branch("on_card", ...)` reads the
    existing bool column `on_card`, the same as an identity step
    `def on_card(on_card: bool) -> bool: return on_card`.

    Parameters
    ----------
    modifies : Sequence[str]
        the names the branch passes on; they keep their earlier
        value on rows whose arm doesn't write them. Anything else an arm
        (or the condition) writes stays inside the branch: reading it
        after the branch, or emitting it by bare name, is an error, but
        `.emit("name@path")` on the enclosing flow still outputs it. An
        arm's own `.emit("name")` outputs it too (each scorecard's points
        in a branch of segment scorecards): each row takes the value of the
        arm it took, or null if that arm emits no such name.
    null_handling : str
        what a null condition (a condition step returning `None`) does:
        `"error"` (the default) raises `ValueError` naming the branch;
        `"otherwise"` runs the last arm (the false arm of a bool condition,
        or nothing for a single arm); or the name of an arm to run it. An
        anonymous arm is named `arm0`, `arm1` and so on by position (`arm1_2`
        if another arm is already named `arm1`). A loop's null condition
        always stops the loop.
    suppress_checks : Sequence[str]
        check aliases or codes to silence for every step inside.

    Examples
    --------
    ```python
    by_sector = branch(is_private, cap_private, cap_public, modifies=["term_cap"], name="by_sector")
    flow(term_cap, by_sector, name="term").emit("is_private@term/by_sector/is_private")
    ```
    """
    if not arms:
        raise WiringError(f"branch {name!r} needs at least one arm, got {len(arms)}")
    if not modifies:
        raise WiringError(f"branch {name!r} needs modifies=[...]: the names its arms may change")
    if isinstance(condition, str):
        condition = _column_condition(condition, nullable=True)
    given = tuple(map(as_step, arms))
    taken = {a.name for a in given}

    def unused(i: int) -> str:
        # An anonymous arm would share the branch's path, so it is named by position, around the names arms have.
        name, k = f"arm{i}", 1
        while name in taken:
            k += 1
            name = f"arm{i}_{k}"
        taken.add(name)
        return name

    steps = tuple(a if a.name is not None else a.named(unused(i)) for i, a in enumerate(given))
    implicit_else = len(steps) == 1
    if implicit_else:
        steps += (SequentialStep((), name=unused(1)),)
    if null_handling not in ("error", "otherwise") and null_handling not in [a.name for a in steps]:
        raise WiringError(f"branch {name!r}: null_handling={null_handling!r} is not 'error', 'otherwise' or an arm "
                          f"name ({', '.join(repr(a.name) for a in steps)})")
    return BranchStep(as_step(condition), steps, tuple(modifies), name=name, id=id, implicit_else=implicit_else,
                      null_handling=null_handling, suppress_checks=tuple(suppress_checks))
