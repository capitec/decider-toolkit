from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Sequence

from pydantic.fields import FieldInfo

from decikit._utils.function_dispatch import CompileProperties
from decikit.pipeline._engine.ir.decls import Input, NullPolicy, ParamDecl
from decikit.pipeline._engine.ir.nodes import CallNode
from decikit.pipeline._engine.params import InputRef, ParamSpec, call_with_defaults, harvest
from decikit.pipeline._engine.params.harvest import named_tuple_of
from decikit.pipeline.steps._base import Bindable, DataclassStep

if TYPE_CHECKING:
    from decikit._utils.function_dispatch import Dispatcher
    from decikit.pipeline._engine.ir.context import IRContext


@dataclass(frozen=True, slots=True, eq=False)
class FunctionStep(DataclassStep, Bindable):
    """One scalar function as a step; still callable as the plain function.

    Inputs, params and null policies come from the signature; it writes the
    function's name, or the fields of a `NamedTuple` it returns. Build one with
    `step()` or `fn.bind()`.
    """

    # Origins name the public import path.
    __module__ = "decikit.pipeline.steps"
    kind = "function"

    fn: Callable
    written: tuple[str, ...]
    nogil: bool = False
    bound: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        DataclassStep.__post_init__(self)
        harvest(self.fn, self.written)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        taken = list(inspect.signature(self.fn).parameters)[:len(args)]
        defaults = {k: v for k, v in self.bound if k not in taken and not isinstance(v, InputRef)}
        return call_with_defaults(self.fn, *args, **{**defaults, **kwargs})

    @property
    def outputs(self) -> tuple[str, ...]:
        """The names this step writes, after any `relabel`.

        Examples
        --------
        ```python
        probability_default.bind().relabel(writes={"probability_default": "pd"}).outputs  # ("pd",)
        ```
        """
        renamed = dict(self.writes)
        return tuple(renamed.get(n, n) for n in self.written)

    @property
    def output(self) -> Any:
        """The one name this step writes, to wire it to a later step: `input(score.output)`.

        A step writing the fields of a `NamedTuple` gives that tuple of names, so
        `input(split.output.low)` follows a rename and a typo fails at once.

        Examples
        --------
        ```python
        pd = probability_default.bind(credit_score=input(score.output, missing=10))
        ```
        """
        names = self.outputs
        if len(names) == 1:
            return names[0]
        made = named_tuple_of(self.fn)
        if made is None:
            raise TypeError(f"{self.name} writes {len(names)} names {names}; use .outputs, or return a NamedTuple")
        return made(*names)

    @classmethod
    def bind(cls, function: Dispatcher, /, **values: Any) -> FunctionStep:
        """The step a `decikit_function` makes by default: its first overload, wired by `values`.

        The first overload is the scalar one the engine compiles; the others
        only serve direct calls. Each keyword is an argument of the function:
        a param takes a value (its new default) or a `param(...)`, an input
        takes `input("column", missing=...)`. An argument left out is as the
        function declares it. The step writes the function's name, or the fields
        of the `NamedTuple` it returns; rename with `relabel`. `nogil` and
        `suppress_checks` come from `decikit_function(compile=...)`.

        Examples
        --------
        ```python
        strict = credit_score.bind(base_score=600)   # FunctionStep.bind(credit_score, base_score=600)
        pd = probability_default.bind(credit_score=input("score", missing=10), base_score=param(600))
        ```
        """
        first = function.overloads[0]
        # The public name is the column, not the first overload's own (`_scaled` for `decikit_function(_scaled, name="scaled")`).
        output = None if named_tuple_of(first) else function.__name__
        made = step(first, output=output, name=function.__name__, nogil=function.compile.nogil)
        return made.with_defaults(**values)

    def with_defaults(self, **values: Any) -> FunctionStep:
        """A copy wired by `values`: a value or `param(...)` for a param, `input(...)` for an input.

        Examples
        --------
        ```python
        strict = cap_by_income.with_defaults(cap=36.0)
        ```
        """
        inputs, params, _ = harvest(self.fn, self.written)
        kinds = {**{i.arg: "input" for i in inputs}, **{p.name: "param" for p in params}}
        unknown = sorted(set(values) - set(kinds))
        if unknown:
            raise ValueError(f"{self.name}.bind(): unknown argument(s) {unknown}; its arguments are {list(kinds)}")
        for k, v in values.items():
            if kinds[k] == "input" and not isinstance(v, InputRef):
                raise TypeError(f"{self.name}.bind(): '{k}' is an input; wire it with input('column'), not {v!r}")
            if kinds[k] == "param" and isinstance(v, InputRef):
                raise TypeError(f"{self.name}.bind(): '{k}' is a param; give it a value or param(...), not input()")
        return replace(self, bound=tuple({**dict(self.bound), **values}.items()))

    def with_compile(self, properties: CompileProperties | None = None, /, **changes: Any) -> FunctionStep:
        """A copy compiled with `properties`, or with this step's own after `changes`.

        Examples
        --------
        ```python
        fast = ratio.bind().with_compile(nogil=True)
        safe = ratio.bind().with_compile(SAFE_PROPERTIES, nogil=False)
        ```
        """
        current = properties or CompileProperties(self.nogil, tuple(self.suppress_checks))
        made = replace(current, **changes)
        return replace(self, nogil=made.nogil, suppress_checks=tuple(made.suppress_checks))

    def to_ir(self, ctx: IRContext) -> CallNode:
        inputs, params, outputs = harvest(self.fn, self.written)
        bound = dict(self.bound)
        inputs = tuple(_wire(i, bound[i.arg]) if i.arg in bound else i for i in inputs)
        params = tuple(_bind(p, bound[p.name]) if p.name in bound else p for p in params)
        return CallNode(ctx.origin(self), "scalar", self.fn, inputs, outputs, params, nogil=self.nogil)


def _wire(decl: Input, ref: InputRef) -> Input:
    if ref.fills:
        return replace(decl, name=ref.name, null_policy=NullPolicy.MISSING_AS, fill=ref.missing)
    return replace(decl, name=ref.name)


def _bind(decl: ParamDecl, value: Any) -> ParamDecl:
    if isinstance(value, ParamSpec):
        info = value.field_info if value.field_info is not None else decl.field_info
        return replace(decl, default=value.default, required=value.required, field_info=info,
                       shared_key=value.shared_key, on_invalid=value.on_invalid)
    info = None if decl.field_info is None else FieldInfo.merge_field_infos(decl.field_info, default=value)
    return replace(decl, default=value, required=False, field_info=info)


def step(
    fn: Callable | None = None,
    /,
    *,
    name: str | None = None,
    output: str | None = None,
    outputs: tuple[str, ...] | None = None,
    nogil: bool = False,
    id: str | None = None,
    suppress_checks: Sequence[str] = (),
) -> Any:
    """Make a function a step, directly or as a decorator.

    Only needed to override defaults: plain functions convert wherever a step
    is expected. Two plain functions can't be joined with `|` (Python has no
    `|` for functions): write `step(f) | g` or `flow(f, g)`.

    Plain arguments are request fields (or earlier steps' outputs), read per
    record by name. `param()` arguments are configuration from the params
    document, fixed for the run; never declare request data as a `param()`:

    ```python
    def affordable(ratio: float, min_ratio: float = param(0.3)) -> bool:
        return ratio >= min_ratio   # ratio: per record; min_ratio: params document
    ```

    Parameters
    ----------
    name : str | None
        the step's name in paths (default: the function's name).
    output : str | None
        the one name it writes (default: the function's name, or
        `name` for a lambda; the fields of a returned `NamedTuple`). Several steps writing one name in a `flow`
        is a waterfall: later wins.
    outputs : tuple[str, ...] | None
        several names it writes; the return annotation must be a
        `tuple[...]` of the same length.
    nogil : bool
        release the GIL in compiled code.
    id : str | None
        an optional opaque 12-hex durable id (`"0123abcdef45"`), carried in
        the step's `Origin` alongside name/path/source.
    suppress_checks : Sequence[str]
        check aliases or codes to silence for this step (by alias, e.g. `"int64_overflow"`, or code).

    Examples
    --------
    ```python
    @step(output="term_cap", suppress_checks=["int64_overflow"])
    def cap_by_income(term_cap: float, cap: float = param(48.0)) -> float:
        return min(term_cap, cap)

    @step(outputs=("band", "band_score"))
    def banding(ratio: float) -> tuple[int, float]:
        return (1, 10.0) if ratio > 2 else (0, 0.0)

    double = step(lambda x: x * 2, name="dbl")   # writes "dbl"
    ```
    """
    if output is not None and outputs is not None:
        raise TypeError("step() takes output= or outputs=, not both")

    def make(fn: Callable) -> FunctionStep:
        # A lambda's __name__ is "<lambda>", never a useful column name.
        default = name if name is not None and fn.__name__ == "<lambda>" else fn.__name__
        returned = named_tuple_of(fn)
        names = (output,) if output is not None else tuple(outputs) if outputs is not None else returned._fields if returned else (default,)
        return FunctionStep(fn, names, nogil, name=fn.__name__ if name is None else name, id=id, suppress_checks=tuple(suppress_checks))

    return make if fn is None else make(fn)
