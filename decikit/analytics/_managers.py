"""`BoundFunction`: a step a `decikit_function` binds to with each argument wired, by `bind=BoundFunction.bind`."""
from __future__ import annotations

import inspect
import types
import typing as t
from dataclasses import dataclass

from decikit.pipeline._engine.ir.decls import Input, NullPolicy, Output, ParamDecl, nullable
from decikit.pipeline.ir import CallNode
from decikit.pipeline._engine.params import InputRef, MissingAs, ParamSpec
from decikit.pipeline.steps._base import Bindable, DataclassStep

if t.TYPE_CHECKING:
    from decikit._utils.function_dispatch import Dispatcher

_SCALARS = (int, float, bool, str)


@dataclass(frozen=True, slots=True, eq=False)
class BoundFunction(DataclassStep, Bindable):
    """A per-record function with each argument wired: an input column, a param or a fixed value.

    An argument left out reads the input column of its own name, or keeps its default;
    a `missing_as` default reads the column and fills its nulls.

    Examples
    --------
    ```python
    @decikit_function(bind=BoundFunction.bind)
    def margin(price: float, cost: float, floor: float = 0.0) -> float: ...

    margin.bind(price=input("p", missing=0.0), floor=param(1.0))
    ```
    """

    kind = "function"

    fn: t.Callable
    args: tuple[tuple[str, t.Any], ...]

    @classmethod
    def bind(cls, function: Dispatcher, /, **args: t.Any) -> BoundFunction:
        """A step of the per-record overload: each of `args` is an `input()`, a `param()` or a fixed value."""
        # The per-record version is the overload taking only plain numbers and text; the numba kernel is that function.
        for fn in function.overloads:
            params = inspect.signature(fn, eval_str=True).parameters
            if all(_scalar(p.annotation) for p in params.values()):
                break
        else:
            raise TypeError(f"{function.__name__} has no per-record overload (all arguments float, int, bool or str)")
        unknown = sorted(set(args) - set(params))
        if unknown:
            raise TypeError(f"{function.__name__}.bind(): no argument(s) {unknown}; its arguments are {list(params)}")
        return cls(fn, tuple(args.items()), name=function.__name__)

    def to_ir(self, ctx: t.Any) -> CallNode:
        sig = inspect.signature(self.fn, eval_str=True)
        given = dict(self.args)
        inputs, params, consts = [], [], []
        for p in sig.parameters.values():
            ann = t.Any if p.annotation is p.empty else p.annotation
            d = p.default
            v = given.get(p.name, InputRef(p.name) if d is p.empty else
                          InputRef(p.name, d.fill) if isinstance(d, MissingAs) else d)
            if isinstance(v, InputRef):
                policy = NullPolicy.MISSING_AS if v.fills else NullPolicy.OPTIONAL if nullable(ann) else NullPolicy.REQUIRED
                inputs.append(Input(v.name, ann, policy, v.missing if v.fills else None, arg=p.name))
            elif isinstance(v, ParamSpec):
                params.append(ParamDecl(p.name, ann, v.default, v.field_info, v.required, v.shared_key, v.on_invalid,
                                        arg=p.name))
            else:
                consts.append((p.name, v))
        ret = float if sig.return_annotation is sig.empty else sig.return_annotation
        return CallNode(ctx.origin(self), "scalar", self.fn, tuple(inputs), (Output(self.name, ret),),
                        tuple(params), consts=tuple(consts))


def _scalar(annotation: t.Any) -> bool:
    members = t.get_args(annotation) if t.get_origin(annotation) in (t.Union, types.UnionType) else (annotation,)
    return all(m in _SCALARS for m in members if m is not type(None))

