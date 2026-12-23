from __future__ import annotations

import math
import typing as t
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, field_validator, model_validator

from decikit.pipeline._engine.ir.decls import Input, NullPolicy, Output, ParamDecl
from decikit.pipeline._engine.ir.nodes import CallNode, SequenceNode
from decikit.pipeline.steps._base import Bindable
from decikit.pipeline.steps._configurable import ConfigurableStep
from decikit.pipeline.steps._values import ParamRef, Value
from decikit.pipeline.steps.scorecard import _kernels as kernels
from decikit.types.bins import Bin, Bins, NanHandling, ScoredBins, _missing_index, _values

if t.TYPE_CHECKING:
    from decikit._utils.function_dispatch import Dispatcher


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


def _split(ctx: t.Any, **values: t.Any) -> tuple[tuple, tuple]:
    resolved = {arg: ctx.value(v, float, arg=arg) for arg, v in values.items()}
    return (tuple(v for v in resolved.values() if isinstance(v, ParamDecl)),
            tuple((a, v) for a, v in resolved.items() if not isinstance(v, ParamDecl)))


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
    def from_bins(cls, bins: Bins, name: str, value: t.Callable[[int, Bin], float] | None = None,
                  default: float | None = None, output: str | None = None,
                  nan_handling: NanHandling = "missing") -> ScoredVariable:
        """The variable `name` scores like `bins`: each bin's `points`, or `value(index, bin)`; `closed="left"` has no kernel yet.

        A value in no bin scores `default` (default: `bins.default_points`), and a null or NaN the missing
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
            default = getattr(bins, "default_points", 0.0)
        extra = {} if output is None else {"value_output_name": output}
        return cls(variable_name=name, bins=out, default=DefaultBin(value=default), missing=missing,
                   nan_handling=nan_handling, **extra)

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


class PointsStep(ConfigurableStep, Bindable):
    """A points scorecard: each variable's points, and their sum in `output_name`.

    Every bound and every points value is a `Value[float]`, so moving a bin
    edge through the params document never rebuilds anything. Bins are
    checked in order, values bins first; a null or NaN input scores the missing bin, else the default.
    A variable's params live under `<scorecard>/<variable_name>`. Two variables, or a variable and the
    total of several, may not write one column.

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

    @model_validator(mode="after")
    def _unique_outputs(self) -> PointsStep:
        writes = [(repr(v.variable_name) if hasattr(v, "variable_name") else "a constant",
                   {v.output(), getattr(v, "variable", v).output()}) for v in self.variables]
        # The total of one variable repeats its points, so it may take their column.
        if len(writes) > 1:
            writes.append(("the total", {self.output_name}))
        writer: dict[str, str] = {}
        for who, names in writes:
            for name in sorted(names):
                if name in writer:
                    raise ValueError(f"Duplicate output name '{name}' found in ScoreCard '{self.name}': "
                                     f"{writer[name]} and {who} both write it. Give each its own output name.")
                writer[name] = who
        return self

    @classmethod
    def from_bins(cls, bins: ScoredBins | t.Mapping[str, ScoredBins], name: str = "scorecard",
                  output_name: str = "score", nan_handling: NanHandling = "missing") -> PointsStep:
        """A scorecard of scored bins: one `ScoredBins` (named by its `feature`), or a dict of them by feature.

        Each variable's points are written to `{variable}_points`, as `apply_scorecard` writes them. A NaN
        input scores as a null does; `nan_handling="error"` raises on it instead.

        Examples
        --------
        ```python
        PointsStep.from_bins({"age": age_bins, "income": income_bins}).run(df)
        ```
        """
        if isinstance(bins, ScoredBins):
            if bins.feature is None:
                raise ValueError("a single ScoredBins needs a feature; set it, or pass a dict by feature")
            bins = {bins.feature: bins}
        variables = [ScoredVariable.from_bins(b, k, output="{variable_name}_points", nan_handling=nan_handling)
                     for k, b in bins.items()]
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
    def bind(cls, function: Dispatcher, /, scorecard: ScoredBins | t.Mapping[str, ScoredBins], *,
             output_name: str = "score", nan_handling: NanHandling = "missing") -> PointsStep:
        """The step a `decikit_function` with `bind=PointsStep.bind` makes: `from_bins(scorecard, ...)`.

        Examples
        --------
        ```python
        points.bind("card", scorecard={"age": age_bins, "income": income_bins}).run(df)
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
def _scorer(bins: ScoredBins, nan_handling: NanHandling) -> tuple[t.Callable, tuple]:
    _, consts, text = ScoredVariable.from_bins(bins, bins.feature or "x", nan_handling=nan_handling).tables(lambda v: v)
    return kernels.score_levels if text else kernels.score_bins, tuple(v for _, v in consts)


def points_of(bins: ScoredBins, value: t.Any, nan_handling: NanHandling = "missing") -> float:
    """The points of one value, as `PointsStep` scores it: a number, a category, a special code or `None`.

    A null or NaN scores the missing bin's points (`nan_handling="error"` raises on a NaN), and a value
    in no bin `bins.default_points`.

    Examples
    --------
    ```python
    points_of(age_bins, 31)     # 10.0
    ```
    """
    score, consts = _scorer(bins, nan_handling)
    return score((value,), (), consts)[0]


class BinsStep(ConfigurableStep, Bindable):
    """One feature mapped through its bins to a number per record: the WOE or the bin index.

    It runs the scorecard kernel with each bin's WOE (or index) in place of its
    points. A value in no bin, a null and a NaN take the missing bin's value; `nan_handling="error"`
    raises on a NaN.

    Examples
    --------
    ```python
    step = apply_bins.bind(bins=income_bins)               # writes income_woe
    step = apply_bins.bind(bins=income_bins, to="index")   # writes income_index
    ```
    """

    type: t.Literal["bins"] = "bins"
    variable: ScoredVariable

    @classmethod
    def from_bins(cls, bins: Bins, feature: str | None = None, to: t.Literal["woe", "index"] = "woe",
                  name: str | None = None, nan_handling: NanHandling = "missing") -> BinsStep:
        """The step that maps `feature` (default: `bins.feature`) to its bin's WOE or index.

        Examples
        --------
        ```python
        BinsStep.from_bins(income_bins, to="index").run(df)
        ```
        """
        feature = feature or bins.feature
        if feature is None:
            raise ValueError("Bins without a feature need feature=, the input column to read")
        if to not in ("woe", "index"):
            raise ValueError(f"a bins step writes 'woe' or 'index', not {to!r}; a label needs apply_bins on a frame")
        values = [float(v) for v in _values(bins, to)]
        missing = _missing_index(bins)
        variable = ScoredVariable.from_bins(bins, feature, lambda i, b: values[i],
                                            default=math.nan if missing is None else values[missing],
                                            output=f"{{variable_name}}_{to}", nan_handling=nan_handling)
        return cls(name=name or f"{feature}_{to}", variable=variable)

    @classmethod
    def bind(cls, function: Dispatcher, /, bins: Bins, *, to: t.Literal["woe", "index"] = "woe",
             feature: str | None = None, nan_handling: NanHandling = "missing") -> BinsStep:
        """The step a `decikit_function` with `bind=BinsStep.bind` makes: `from_bins(bins, feature, to)`.

        Examples
        --------
        ```python
        apply_bins.bind(bins=income_bins, to="woe").run(df)
        ```
        """
        return cls.from_bins(bins, feature, to, nan_handling=nan_handling)

    @property
    def output(self) -> str:
        """The column this step writes, after any `relabel`."""
        name = self.variable.output()
        return dict(self.writes).get(name, name)

    def to_ir(self, ctx: t.Any) -> SequenceNode:
        inner = ctx.child(self.name)
        nodes = self.variable.nodes(inner, self)
        return SequenceNode(ctx.origin(self), tuple(nodes), tuple(o.name for n in nodes for o in n.outputs))
