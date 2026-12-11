"""`BinsStep`: every feature of a `Bins` mapped through its fitted bins to its WOE or bin index, the step `apply_bins.bind` makes."""
from __future__ import annotations

import math
import typing as t

from pydantic import Field, model_validator

from decikit.analytics.binning.schema import ScoredVariable
from decikit.pipeline.ir import SequenceNode
from decikit.pipeline.steps import Bindable, ConfigurableStep
from decikit.types.bins import Bins, FeatureBins, NanHandling, _missing_index, _values

if t.TYPE_CHECKING:
    from decikit._utils.function_dispatch import Dispatcher

__all__ = ["BinsStep"]


class BinsStep(ConfigurableStep, Bindable):
    """Each feature of a `Bins` mapped through its bins to a number per record: the WOE or the bin index.

    Every feature is its own `ScoredVariable`, lowered to its own compiled node that reads one
    column and writes `{feature}_woe` (or `{feature}_index`), so a record never reaches the compiled
    code as a dict. It runs the scorecard kernel with each bin's WOE (or index) in place of its
    points. A value in no bin, a null and a NaN take the missing bin's value; `nan_handling="error"`
    raises on a NaN. The step reads a column for every feature in its `Bins`; bind a smaller `Bins`
    to read fewer.

    Examples
    --------
    ```python
    step = apply_bins.bind(bins=bins)               # writes age_woe, income_woe, ...
    step = apply_bins.bind(bins=bins, to="index")   # writes age_index, income_index, ...
    ```
    """

    type: t.Literal["bins"] = "bins"
    variables: list[ScoredVariable] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _one_variable(cls, data: t.Any) -> t.Any:
        # A document up to v0.1.1 maps one feature, under `variable`.
        if isinstance(data, dict) and "variable" in data and "variables" not in data:
            data = {k: v for k, v in data.items() if k != "variable"} | {"variables": [data["variable"]]}
        return data

    @classmethod
    def from_bins(cls, bins: Bins, to: t.Literal["woe", "index"] = "woe", name: str | None = None,
                  nan_handling: NanHandling = "missing") -> BinsStep:
        """The step that maps every feature of `bins` to its bin's WOE or index.

        Examples
        --------
        ```python
        BinsStep.from_bins(bins, to="index").run(df)
        ```
        """
        if isinstance(bins, FeatureBins):
            wrap = "Bins.of(bins)" if bins.feature else "Bins.of(<feature>=bins)"
            raise TypeError(f"a bins step takes the Bins of every feature, not one FeatureBins; wrap it: {wrap}")
        if to not in ("woe", "index"):
            raise ValueError(f"a bins step writes 'woe' or 'index', not {to!r}; a label needs apply_bins on a frame")
        return cls(name=name or f"bins_{to}",
                   variables=[_variable(feature, b, to, nan_handling) for feature, b in bins.items()])

    @classmethod
    def bind(cls, function: Dispatcher, /, bins: Bins, *, to: t.Literal["woe", "index"] = "woe",
             nan_handling: NanHandling = "missing") -> BinsStep:
        """The step a `decikit_function` with `bind=BinsStep.bind` makes: `from_bins(bins, to)`.

        Examples
        --------
        ```python
        apply_bins.bind(bins=bins, to="woe").run(df)
        ```
        """
        return cls.from_bins(bins, to, nan_handling=nan_handling)

    @property
    def outputs(self) -> tuple[str, ...]:
        """The columns this step writes, one per feature, after any `relabel`."""
        writes = dict(self.writes)
        return tuple(writes.get(v.output(), v.output()) for v in self.variables)

    def to_ir(self, ctx: t.Any) -> SequenceNode:
        inner = ctx.child(self.name)
        nodes = [n for v in self.variables for n in v.nodes(inner, self)]
        return SequenceNode(ctx.origin(self), tuple(nodes), tuple(o.name for n in nodes for o in n.outputs))


def _variable(feature: str, bins: FeatureBins, to: str, nan_handling: NanHandling) -> ScoredVariable:
    """`feature`'s bins as the variable that writes `{feature}_{to}`."""
    values = [float(v) for v in _values(bins, to)]
    missing = _missing_index(bins)
    return ScoredVariable.from_bins(bins, feature, lambda i, b: values[i],
                                    default=math.nan if missing is None else values[missing],
                                    output=f"{{variable_name}}_{to}", nan_handling=nan_handling)
