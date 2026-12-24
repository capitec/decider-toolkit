from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Sequence

from decikit.pipeline._engine.ir.nodes import IRNode, SequenceNode
from decikit.exceptions import WiringError
from decikit.pipeline.steps._base import DataclassStep, Step, as_step

if TYPE_CHECKING:
    from decikit.pipeline._engine.ir.context import IRContext


@dataclass(frozen=True, slots=True, eq=False)
class SequentialStep(DataclassStep):
    """Members run in written order; a later write of a name wins (the waterfall).

    Build one with `flow(...)` or `a | b | c`.
    """

    __module__ = "decikit.pipeline.steps"
    kind = "sequence"

    steps: tuple[Step, ...]
    name: str | None = field(default=None, kw_only=True)
    emits: tuple[str, ...] = ()
    drops: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()

    def emit(self, *names: str) -> SequentialStep:
        """A copy that also outputs these values, which would otherwise be dropped as intermediates.

        `name` is the final value; `name@path` the value one step wrote, with
        `path` relative to this flow (`cap_by_income`) or absolute as in
        `step_map`, run reports and the params document
        (`term/cap_by_income`); `name@*` every version. Values written inside
        a branch arm or by its condition are emitted by path, or by name from
        the arm's own flow: arms emitting one name give one column, where each
        row has its own arm's value, or null if its arm emits none. Inside an
        `each` item an emit adds nothing: the item's outputs are its fields. A
        name no step writes is an input column, and a run without it is a
        `MissingInputError`.

        Examples
        --------
        ```python
        pipeline.emit("disposable_income", "term_cap@*", "term_cap@term/by_sector/cap_private")
        ```
        """
        return replace(self, emits=tuple(dict.fromkeys(self.emits + names)))

    def drop(self, *names: str) -> SequentialStep:
        """A copy that leaves these columns out of its output.

        What goes is the value the name has when this flow ends. If the flow
        is named and part of another, a later step there that writes the name
        again still outputs its value, and an `emit` on the outer flow brings
        the dropped one back. Inside an `each` item, dropping one of its fields
        or a column from outside it is an error.

        Examples
        --------
        ```python
        pipeline.drop("min_net_salary")
        ```
        """
        return replace(self, drops=tuple(dict.fromkeys(self.drops + names)))

    def to_ir(self, ctx: IRContext) -> SequenceNode:
        inner = ctx.child(self.name)
        return self._sequence(ctx, self.steps, [inner.build(s) for s in self.steps])

    def _sequence(self, ctx: IRContext, steps: Sequence[Step], nodes: Sequence[IRNode]) -> SequenceNode:
        children, emits, drops, inputs = [], list(self.emits), list(self.drops), list(self.inputs)
        for s, node in zip(steps, nodes):
            # An anonymous member is transparent: its children join this sequence.
            if s.name is None and isinstance(node, SequenceNode):
                children += node.children_
                emits += node.emits
                drops += node.drops
                inputs += node.inputs
            else:
                children.append(node)
        return SequenceNode(ctx.origin(self), tuple(children), tuple(dict.fromkeys(emits)), tuple(dict.fromkeys(drops)),
                            tuple(dict.fromkeys(inputs)))


def flow(*steps: Any, name: str | None = None, inputs: Sequence[str] | None = None, id: str | None = None,
         suppress_checks: Sequence[str] = ()) -> SequentialStep:
    """Run steps in written order; a later write of a name wins.

    `a | b | c` builds the same flow. Anonymous flows inside are merged in; a
    named flow stays one unit (its members sit under its name). Plain
    functions have no `|`, so a flow of only functions is written `flow(f, g)`
    or `step(f) | g`.

    The output holds the input columns plus the values nothing reads;
    intermediates are dropped. `.emit(...)` keeps them (one version or every
    version of a name) and `.drop(...)` removes columns.

    Parameters
    ----------
    inputs : Sequence[str] | None
        request fields a step reads that resemble a name another step
        produces, e.g. `inputs=["handling_fee_pct"]` next to an output
        `quote_handling_fee_pct`. Declaring them stops the typo heuristic
        from warning or erroring on them.
    suppress_checks : Sequence[str]
        check aliases or codes to silence for every step inside.

    Examples
    --------
    ```python
    term = flow(term_cap, cap_by_income, cap_by_sector, name="term")
    term.emit("term_cap@*").drop("requested_term").run(df)
    ```
    """
    if not steps:
        raise WiringError("flow() needs at least one step")
    return SequentialStep(tuple(map(as_step, steps)), name=name, inputs=tuple(inputs or ()), id=id,
                          suppress_checks=tuple(suppress_checks))
