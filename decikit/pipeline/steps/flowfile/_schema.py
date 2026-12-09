"""The flow-file shape: a root document and its step, flow, dag, branch, loop, each and optimise nodes."""
from __future__ import annotations

import inspect
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from decikit.exceptions import WiringError
from decikit._utils.suggest import hint
from decikit.pipeline.registry import BaseRegistryModule
from decikit.pipeline.steps._branch import _column_condition, branch
from decikit.pipeline.steps._configurable import ConfigurableStep
from decikit.pipeline.steps._dag import dag
from decikit.pipeline.steps._each import each
from decikit.pipeline.steps._loop import loop
from decikit.pipeline.steps._optimise import optimise
from decikit.pipeline.steps._sequential import flow

if TYPE_CHECKING:
    from decikit.pipeline.steps._base import Step
    from decikit.pipeline.steps.flowfile._load import _Context


class ExprCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expr: str
    feature_types: dict[str, str] | None = None


Condition = str | ExprCondition


class RootDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flow: str
    components: str | None = None
    id: str | None = None
    suppress_checks: list[str] = []
    steps: list[dict[str, Any]] = Field(min_length=1)


class Node(BaseRegistryModule, root=True):
    """A flow-file node. Each subclass registers under its `type` alias, the key a node of its kind is written with.

    Examples
    --------
    ```python
    Node.registered()["loop"] is LoopNode   # {loop: x, while: ..., ...} loads as a LoopNode
    ```
    """

    model_config = ConfigDict(extra="forbid")

    @abstractmethod
    def build(self, loc: str, ctx: _Context) -> Step:
        """The `Step` this node declares; `loc` names it in errors."""


class StepNode(Node):
    type: Literal["step"] = "step"
    step: str
    as_: str | None = Field(None, alias="as")
    suppress_checks: list[str] = []
    path_columns: str | None = None

    def build(self, loc: str, ctx: _Context) -> Step:
        built = ctx.resolve_name(self.step, loc)
        built = built.named(self.as_) if self.as_ else built
        if self.path_columns is not None:
            fn = ctx.components_index.get(self.path_columns)
            if not inspect.isfunction(fn):
                raise WiringError(f"{loc}: path_columns {self.path_columns!r} is not a function in components."
                                  f"{hint(self.path_columns, [n for n, f in ctx.components_index.items() if inspect.isfunction(f)])}")
            if "path_columns" not in getattr(type(built), "model_fields", {}):
                raise WiringError(f"{loc}: step {self.step!r} takes no path_columns; only a tree does")
            built = built._replace(path_columns=fn)
        if not self.suppress_checks:
            return built
        merged = tuple(dict.fromkeys((*built.suppress_checks, *self.suppress_checks)))
        return built._replace(suppress_checks=list(merged) if isinstance(built, ConfigurableStep) else merged)


class FlowNode(Node):
    type: Literal["flow"] = "flow"
    flow: str
    steps: list[dict[str, Any]] | None = None
    id: str | None = None
    suppress_checks: list[str] = []

    def build(self, loc: str, ctx: _Context) -> Step:
        matches = ctx.flow_files(self.flow)
        if self.steps is not None:
            if matches:
                raise WiringError(f"{loc}: flow {self.flow!r} has inline steps, but {matches[0]} also exists")
            built = ctx.build_list(self.steps, loc)
            return flow(*built, name=self.flow, id=self.id, suppress_checks=self.suppress_checks)
        built = ctx.flow_reference(self.flow, matches, loc)
        return built._replace(suppress_checks=(*built.suppress_checks, *self.suppress_checks)) if self.suppress_checks else built


class DagNode(Node):
    type: Literal["dag"] = "dag"
    dag: str
    steps: list[dict[str, Any]]
    inputs: list[str] | None = None
    id: str | None = None
    suppress_checks: list[str] = []

    def build(self, loc: str, ctx: _Context) -> Step:
        return dag(*ctx.build_list(self.steps, f"{loc}.steps"), name=self.dag, inputs=self.inputs,
                   id=self.id, suppress_checks=self.suppress_checks)


class BranchNode(Node):
    type: Literal["branch"] = "branch"
    branch: str
    when: Condition
    modifies: list[str]
    then: list[dict[str, Any]]
    else_: list[dict[str, Any]] | None = Field(None, alias="else")
    null_handling: str = "error"
    id: str | None = None
    suppress_checks: list[str] = []

    def build(self, loc: str, ctx: _Context) -> Step:
        condition = ctx.resolve_condition(self.when, self.branch, "when", loc)
        arms = [ctx.flow_or_single(self.then, f"{loc}.then")]
        if self.else_ is not None:
            arms.append(ctx.flow_or_single(self.else_, f"{loc}.else"))
        return branch(condition, *arms, modifies=self.modifies, name=self.branch, id=self.id,
                      null_handling=self.null_handling, suppress_checks=self.suppress_checks)


class LoopNode(Node):
    type: Literal["loop"] = "loop"
    loop: str
    while_: Condition = Field(alias="while")
    carries: list[str]
    max: int
    steps: list[dict[str, Any]]
    id: str | None = None
    suppress_checks: list[str] = []

    def build(self, loc: str, ctx: _Context) -> Step:
        condition = ctx.resolve_condition(self.while_, self.loop, "while", loc)
        if isinstance(condition, str):
            condition = _column_condition(condition)
        body = ctx.flow_or_single(self.steps, f"{loc}.steps")
        return loop(condition, body, carries=self.carries, max_iterations=self.max, name=self.loop, id=self.id,
                    suppress_checks=self.suppress_checks)


class EachNode(Node):
    type: Literal["each"] = "each"
    each: str
    column: str
    steps: list[dict[str, Any]]
    output: str | None = None
    id: str | None = None
    suppress_checks: list[str] = []

    def build(self, loc: str, ctx: _Context) -> Step:
        return each(self.column, ctx.flow_or_single(self.steps, f"{loc}.steps"), name=self.each,
                    output=self.output, id=self.id, suppress_checks=self.suppress_checks)


class OptimiseNode(Node):
    type: Literal["optimise"] = "optimise"
    optimise: str
    count: list[dict[str, Any]]
    evaluate: list[dict[str, Any]]
    score: str = "score"
    disqualify: list[dict[str, Any]] | None = None
    max_candidates: int
    id: str | None = None
    suppress_checks: list[str] = []

    def build(self, loc: str, ctx: _Context) -> Step:
        disqualify = ctx.flow_or_single(self.disqualify, f"{loc}.disqualify") if self.disqualify else None
        return optimise(
            ctx.flow_or_single(self.count, f"{loc}.count"), ctx.flow_or_single(self.evaluate, f"{loc}.evaluate"),
            score=self.score, disqualify=disqualify, max_candidates=self.max_candidates, name=self.optimise,
            id=self.id, suppress_checks=self.suppress_checks)
