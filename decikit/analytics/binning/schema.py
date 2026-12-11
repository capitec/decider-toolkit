"""The bin-variable grammar: one input mapped through its bins to a number, as `BinsStep` and `PointsStep` lower it.

`ScoredVariable` and its bins (`BoundBin`, `ValuesBin`, `DefaultBin`) are the shared part of the `"bins"` and
`"scorecard"` documents. `decikit.analytics.scoring.schema` re-exports them next to the scorecard-only kinds.
"""
from __future__ import annotations

import math
import typing as t
from functools import cached_property

import numpy as np
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

from decikit.analytics.binning import _kernels as kernels
from decikit.pipeline.ir import CallNode, Input, NullPolicy, Output, ParamDecl
from decikit.pipeline.steps import ConfigurableStep, ParamRef, Value
from decikit.types.bins import Bin, FeatureBins, NanHandling

__all__ = ["BoundBin", "DefaultBin", "ScoredVariable", "ValuesBin", "VariableBin"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DefaultBin(_Model):
    """The points a variable scores when no bin matches, or its input is null.

    Examples
    --------
    ```python
    {"value": 0, "name": "unknown"}
    ```
    """

    value: Value[float]
    name: t.Optional[str] = None


class BoundBin(DefaultBin):
    """Points for `lower_bound < x <= upper_bound`; a missing bound is taken from the neighbouring bin, or is open.

    A literal bound of `0` counts as missing, so a first bin of `lower_bound: 0` is open below. Give
    the bound as a param with a default of `0` to keep it.

    Examples
    --------
    ```python
    {"value": 10, "lower_bound": 25, "upper_bound": {"param": "old", "default": 60}}
    ```
    """

    lower_bound: t.Optional[Value[float]] = None
    upper_bound: t.Optional[Value[float]] = None


class ValuesBin(DefaultBin):
    """Points for an input equal to one of `items`; checked before any `BoundBin`.

    A bool input is the text item `"true"` or `"false"`, as `fit_bins` levels a Boolean feature.

    Examples
    --------
    ```python
    {"value": 15, "items": ["gold", "platinum"]}
    ```
    """

    items: list[t.Union[int, float, str]] = Field(default_factory=list)


def _bin_tag(b: t.Any) -> str:
    return "values" if (("items" in b) if isinstance(b, dict) else isinstance(b, ValuesBin)) else "bound"


VariableBin = t.Annotated[
    t.Union[t.Annotated[BoundBin, Tag("bound")], t.Annotated[ValuesBin, Tag("values")]], Discriminator(_bin_tag)
]


def _num(v: t.Any) -> t.Any:
    return v.default if isinstance(v, ParamRef) else v


class ScoredVariable(_Model):
    """One input binned into points, written to `value_output_name` (`{variable_name}` is filled in).

    With `strict` (the default) consecutive bound bins must meet exactly; otherwise gaps score the default.
    A null scores `missing` if set, else the default. A NaN does the same with `nan_handling: "missing"` (the
    default); `"error"` raises a `ValueError` naming the variable.

    Examples
    --------
    ```python
    {"type": "scored", "variable_name": "age", "default": {"value": 0},
     "bins": [{"value": 5, "upper_bound": 25}, {"value": 10, "lower_bound": 25}]}
    ```
    """

    type: t.Literal["scored"] = "scored"
    variable_name: str
    bins: list[VariableBin]
    default: DefaultBin
    missing: t.Optional[DefaultBin] = None
    strict: bool = True
    nan_handling: NanHandling = "missing"
    value_output_name: str = "{variable_name}_score"

    @model_validator(mode="after")
    def _check_bins(self) -> ScoredVariable:
        seen: set = set()
        last, last_i, highest = None, -1, -math.inf
        for i, b in enumerate(self.bins):
            if isinstance(b, ValuesBin):
                dup = seen & set(b.items)
                if dup:
                    raise ValueError(f"Duplicate values {dup} found in ValuesBin at index {i}")
                seen |= set(b.items)
                continue
            lo, hi = _num(b.lower_bound), _num(b.upper_bound)
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError(f"BoundBin at index {i} has lower_bound >= upper_bound")
            for label, bound in (("lower_bound", lo), ("upper_bound", hi)):
                if bound is None:
                    continue
                if bound < highest:
                    raise ValueError(
                        f"BoundBin at index {i} has {label} {bound} which is less than previous highest_bound "
                        f"{highest}. Bound bins must be in order and non-overlapping."
                    )
                highest = bound
            if last is not None:
                # A lower bound below the previous upper one already failed the highest_bound check above.
                prev = _num(last.upper_bound)
                if self.strict and prev is not None and lo is not None and lo != prev:
                    raise ValueError(
                        f"BoundBin at index {i} lower_bound ({lo}) must be equal to (in strict mode) previous "
                        f"upper_bound ({prev}) defined in BoundBin at index {last_i}. "
                        "Bound bins must be in order and non-overlapping."
                    )
                if last.upper_bound is None and b.lower_bound is None:
                    raise ValueError(f"Either BoundBin at index {last_i} must define a upper_bound "
                                     f"or BoundBin at index {i} must have a lower_bound.")
            last, last_i = b, i
        return self

    def output(self) -> str:
        return self.value_output_name.format(variable_name=self.variable_name)

    @classmethod
    def from_bins(cls, bins: FeatureBins, name: str, value: t.Callable[[int, Bin], float] | None = None,
                  default: float | None = None, output: str | None = None,
                  nan_handling: NanHandling = "missing") -> ScoredVariable:
        """The variable `name` scores like `bins`: each bin's `points`, or `value(index, bin)`; `closed="left"` has no kernel yet.

        A value in no bin scores `default` (0 when not given), and a null or NaN the missing
        bin's value; `nan_handling="error"` raises on a NaN instead.

        Examples
        --------
        ```python
        ScoredVariable.from_bins(age_bins, "age")                                   # points
        ScoredVariable.from_bins(age_bins, "age", lambda i, b: b.woe, output="age_woe")
        ```
        """
        if bins.closed != "right":
            raise NotImplementedError("only closed='right' bins can be scored")
        value = value or (lambda i, b: getattr(b, "points"))
        out: list = []
        missing = None
        for i, b in enumerate(bins.bins):
            v = value(i, b)
            if b.categories:
                out.append(ValuesBin(value=v, items=list(b.categories), name=b.label))
            elif b.special is None:
                out.append(BoundBin(value=v, lower_bound=b.lower_bound, upper_bound=b.upper_bound, name=b.label))
            elif b.special.code is None:
                missing = DefaultBin(value=v, name=b.label)
            else:
                out.append(ValuesBin(value=v, items=[b.special.code], name=b.label))
        if default is None:
            default = 0.0
        extra = {} if output is None else {"value_output_name": output}
        return cls(variable_name=name, bins=out, default=DefaultBin(value=default), missing=missing,
                   nan_handling=nan_handling, **extra)

    def value_of(self, x: t.Any) -> float:
        """The value one input scores, as this variable's node computes it, with every param at its default.

        A number, a category, a special code, `None` or NaN; a bool is the level `"true"` or `"false"`.

        Examples
        --------
        ```python
        ScoredVariable.from_bins(age_bins, "age").value_of(31)     # 10.0
        ```
        """
        score, consts = self._scorer
        return score((x,), (), consts)[0]

    @cached_property
    def _scorer(self) -> tuple[t.Callable, tuple]:
        _, consts, text = self.tables(_num)
        return kernels.score_levels if text else kernels.score_bins, tuple(v for _, v in consts)

    def tables(self, value: t.Callable[[t.Any], t.Any]) -> tuple[list[ParamDecl], list[tuple[str, t.Any]], bool]:
        """The kernel's params and consts; `value` turns a `Value[float]` into a literal or a `ParamDecl`."""
        bound = [b for b in self.bins if isinstance(b, BoundBin)]
        values = [b for b in self.bins if isinstance(b, ValuesBin)]
        nb = len(bound)
        # `or`, not `is None`: a 0 bound counts as unset, as it always has, so existing scorecards score the same.
        lows = [b.lower_bound or (bound[i - 1].upper_bound if i else None) for i, b in enumerate(bound)]
        highs = [b.upper_bound or (bound[i + 1].lower_bound if i + 1 < nb else None) for i, b in enumerate(bound)]
        slots = [*lows, *highs, *(b.value for b in bound), *(b.value for b in values),
                 (self.missing or self.default).value, self.default.value]
        decls: list[ParamDecl] = []
        lits, where = [], []
        for v in slots:
            r = value(v)
            if isinstance(r, ParamDecl):
                if r not in decls:
                    decls.append(r)
                where.append(decls.index(r))
                r = None
            else:
                where.append(-1)
            lits.append(math.nan if r is None else float(r))
        items = [x for b in values for x in b.items]
        text = any(isinstance(x, str) for x in items)
        on_nan = f"input '{self.variable_name}' is NaN and nan_handling is 'error'"
        on_nan = on_nan if self.nan_handling == "error" else ""
        consts = [("nb", nb), ("vals", np.array(lits)), ("items", np.array(items, object if text else np.float64)),
                  ("item_bin", np.array([k for k, b in enumerate(values) for _ in b.items], np.int64)),
                  ("on_nan", on_nan)]
        if decls:
            consts.append(("slots", np.array(where, np.int64)))
        return decls, consts, text

    def nodes(self, ctx: t.Any, owner: ConfigurableStep) -> list[CallNode]:
        decls, consts, text = self.tables(lambda v: ctx.value(v, float))
        x = Input(self.variable_name, str | None if text else float | None, NullPolicy.OPTIONAL, arg="x")
        fn = kernels.score_levels if text else kernels.score_bins_tuned if decls else kernels.score_bins
        return [CallNode(
            ctx.origin(owner, self.variable_name), "row", fn,
            (x,), (Output(self.output(), float),), tuple(decls), consts=tuple(consts),
        )]
