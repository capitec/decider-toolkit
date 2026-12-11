"""`PointsStep`: a points scorecard as a step, the step `points.bind` makes, and `points_of`, its scalar twin."""
from __future__ import annotations

import typing as t
from functools import lru_cache

from pydantic import Field, field_validator

from decikit.analytics.scoring import _kernels as kernels
from decikit.analytics.scoring.schema import ConstantScore, ScoredVariable, Variable
from decikit.pipeline.ir import CallNode, Input, Output, SequenceNode
from decikit.pipeline.steps import Bindable, ConfigurableStep
from decikit.types.bins import FeatureBins, NanHandling, Scorecard

if t.TYPE_CHECKING:
    from decikit._utils.function_dispatch import Dispatcher

__all__ = ["PointsStep", "ScorecardConfig", "points_of"]


class PointsStep(ConfigurableStep, Bindable):
    """A points scorecard: each variable's points, and their sum in `output_name`.

    Every bound and every points value is a `Value[float]`, so moving a bin
    edge through the params document never rebuilds anything. FeatureBins are
    checked in order, values bins first; a null or NaN input scores the missing bin, else the default.
    A variable's params live under `<scorecard>/<variable_name>`.

    Examples
    --------
    ```python
    card = PointsStep.load({
        "type": "scorecard", "name": "card",
        "variables": [{
            "type": "scored", "variable_name": "age",
            "bins": [{"value": 5, "upper_bound": {"param": "young", "default": 25}},
                     {"value": 10, "lower_bound": {"param": "young", "default": 25}}],
            "default": {"value": 0},
        }],
    })
    card.run(df)                                              # age_score and score
    card.run(df, params={"card": {"age": {"young": 30.0}}})   # retuned edge
    ```
    """

    type: t.Literal["scorecard"] = "scorecard"
    variables: list[Variable] = Field(min_length=1)
    output_name: str = "score"

    @field_validator("variables")
    @classmethod
    def _unique_names(cls, variables: list) -> list:
        names = [v.variable_name for v in variables if not isinstance(v, ConstantScore)]
        dup = next((n for i, n in enumerate(names) if n in names[:i]), None)
        if dup is not None:
            raise ValueError(f"Duplicate variable_name '{dup}' found in ScoreCard variables. "
                             "Each ScoredVariable must have a unique variable_name.")
        return variables

    @classmethod
    def from_bins(cls, scorecard: Scorecard, name: str = "scorecard", output_name: str = "score",
                  nan_handling: NanHandling = "missing") -> PointsStep:
        """The step that scores with `scorecard`: each feature's bin points, and its `default_points` in no bin.

        Each variable's points are written to `{variable}_points`, as `apply_scorecard` writes them. A NaN
        input scores as a null does; `nan_handling="error"` raises on it instead.

        Examples
        --------
        ```python
        PointsStep.from_bins(Scorecard.load("scorecard.json")).run(df)
        ```
        """
        variables = [ScoredVariable.from_bins(b, k, default=scorecard.default_points.get(k, 0.0),
                                              output="{variable_name}_points", nan_handling=nan_handling)
                     for k, b in scorecard.items()]
        return cls(name=name, variables=variables, output_name=output_name)

    @property
    def output(self) -> str:
        """The column the total is written to, after any `relabel`: `input(card.output)` wires the next step to it.

        Examples
        --------
        ```python
        pd = probability_default.bind(credit_score=input(card.output))
        ```
        """
        return dict(self.writes).get(self.output_name, self.output_name)

    @classmethod
    def bind(cls, function: Dispatcher, /, scorecard: Scorecard, *,
             output_name: str = "score", nan_handling: NanHandling = "missing") -> PointsStep:
        """The step a `decikit_function` with `bind=PointsStep.bind` makes: `from_bins(scorecard, ...)`.

        Examples
        --------
        ```python
        points.bind("card", scorecard=card).run(df)
        ```
        """
        return cls.from_bins(scorecard, output_name=output_name, nan_handling=nan_handling)

    def to_ir(self, ctx: t.Any) -> SequenceNode:
        inner = ctx.child(self.name)
        nodes = [n for v in self.variables for n in v.nodes(inner, self)]
        scores = tuple(Input(v.output(), float) for v in self.variables)
        nodes.append(CallNode(inner.origin(self, self.output_name), "row", kernels.total, scores,
                              (Output(self.output_name, float),), ()))
        # Every variable's points are output, not just the total, as reason codes.
        return SequenceNode(ctx.origin(self), tuple(nodes), tuple(o.name for n in nodes for o in n.outputs))


ScorecardConfig = PointsStep


@lru_cache(maxsize=256)
def _variable(bins: FeatureBins, default: float, nan_handling: NanHandling) -> ScoredVariable:
    return ScoredVariable.from_bins(bins, bins.feature or "x", default=default, nan_handling=nan_handling)


def points_of(bins: FeatureBins, value: t.Any, default: float = 0.0, nan_handling: NanHandling = "missing") -> float:
    """The points of one value, as `PointsStep` scores it: a number, a category, a special code or `None`.

    A null or NaN scores the missing bin's points (`nan_handling="error"` raises on a NaN), and a value
    in no bin `default`.

    Examples
    --------
    ```python
    points_of(age_bins, 31)     # 10.0
    ```
    """
    return _variable(bins, default, nan_handling).value_of(value)
