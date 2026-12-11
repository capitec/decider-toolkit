"""The scorecard grammar: the variable kinds of a `"scorecard"` document, with the bin grammar it shares with binning."""
from __future__ import annotations

import typing as t

from pydantic import BaseModel, ConfigDict, Field

from decikit.analytics.binning.schema import BoundBin, DefaultBin, ScoredVariable, ValuesBin, VariableBin
from decikit.analytics.scoring import _kernels as kernels
from decikit.pipeline.ir import CallNode, Input, Output, ParamDecl
from decikit.pipeline.steps import ConfigurableStep, Value

__all__ = [
    "AdjustedVariable", "BoundBin", "ConstantScore", "DefaultBin", "ScoredVariable", "ValuesBin", "Variable", "VariableBin",
]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _split(ctx: t.Any, **values: t.Any) -> tuple[tuple, tuple]:
    resolved = {arg: ctx.value(v, float, arg=arg) for arg, v in values.items()}
    return (tuple(v for v in resolved.values() if isinstance(v, ParamDecl)),
            tuple((a, v) for a, v in resolved.items() if not isinstance(v, ParamDecl)))


class AdjustedVariable(_Model):
    """A scored variable rescaled as `score * scale + offset`, written to `variable_output_name`.

    `{variable_name}` and `{score_value_output_name}` are filled in; the unadjusted score is written too.

    Examples
    --------
    ```python
    {"type": "adjusted", "scale": 2.0, "offset": -5.0, "variable": {"type": "scored", ...}}
    ```
    """

    type: t.Literal["adjusted"] = "adjusted"
    variable: ScoredVariable
    offset: Value[float] = 0.0
    scale: Value[float] = 1.0
    variable_output_name: str = "{variable_name}_adjusted_score"

    @property
    def variable_name(self) -> str:
        return self.variable.variable_name

    def output(self) -> str:
        return self.variable_output_name.format(
            variable_name=self.variable.variable_name, score_value_output_name=self.variable.output())

    def nodes(self, ctx: t.Any, owner: ConfigurableStep) -> list[CallNode]:
        params, consts = _split(ctx, scale=self.scale, offset=self.offset)
        node = CallNode(ctx.origin(owner, self.output()), "scalar", kernels.adjust,
                        (Input(self.variable.output(), float, arg="score"),), (Output(self.output(), float),),
                        params, consts=consts)
        return [*self.variable.nodes(ctx, owner), node]


class ConstantScore(_Model):
    """The same points for every row, written to `output_name`.

    Examples
    --------
    ```python
    {"type": "constant", "score": 600, "output_name": "base_score"}
    ```
    """

    type: t.Literal["constant"] = "constant"
    score: Value[float]
    output_name: str = "constant_score"

    def output(self) -> str:
        return self.output_name

    def nodes(self, ctx: t.Any, owner: ConfigurableStep) -> list[CallNode]:
        params, consts = _split(ctx, score=self.score)
        return [CallNode(ctx.origin(owner, self.output_name), "scalar", kernels.constant, (),
                         (Output(self.output_name, float),), params, consts=consts)]


Variable = t.Annotated[t.Union[ScoredVariable, AdjustedVariable, ConstantScore], Field(discriminator="type")]
