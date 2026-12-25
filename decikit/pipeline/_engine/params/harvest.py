from __future__ import annotations

import inspect
import typing
from typing import Any, Callable

from decikit.pipeline._engine.ir.decls import Input, NullPolicy, Output, ParamDecl, nullable
from decikit.pipeline._engine.params.declare import MissingAs, ParamSpec, is_plain_marker
from decikit.pipeline._engine.params.tables import table_type
from decikit.exceptions import IRError
from decikit.pipeline._engine.types import canonical, decimal_info, unalias

_EMPTY = inspect.Parameter.empty


def named_tuple_of(fn: Callable) -> type | None:
    """The `NamedTuple` class `fn` is annotated to return, if it has several fields.

    Examples
    --------
    ```python
    class Split(NamedTuple):
        low: float
        high: float

    def split(x: float) -> Split: ...

    named_tuple_of(split)._fields  # ("low", "high")
    ```
    """
    try:
        ret = inspect.signature(fn, eval_str=True).return_annotation
    except Exception:  # a bad annotation is `harvest`'s to report, as an IRError
        return None
    fields = getattr(ret, "_fields", ())
    return ret if isinstance(ret, type) and issubclass(ret, tuple) and len(fields) > 1 else None


def _outputs(fn: Callable, names: tuple[str, ...], ret: Any) -> tuple[Output, ...]:
    if len(names) == 1:
        return (Output(names[0], ret),)
    if (record := named_tuple_of(fn)) is not None and len(record._fields) == len(names):
        hints = typing.get_type_hints(record)
        return tuple(Output(n, hints[f]) for n, f in zip(names, record._fields))
    args = typing.get_args(ret) if typing.get_origin(ret) is tuple else ()
    if len(args) != len(names) or Ellipsis in args:
        raise IRError(
            f"{fn.__qualname__}: outputs {names} need a return annotation tuple[...] "
            f"of {len(names)} types, got {ret!r}"
        )
    return tuple(map(Output, names, args))


def param_decl(name: str, annotation: Any, spec: ParamSpec) -> ParamDecl:
    """The declaration of the argument `name: annotation = spec`."""
    if spec.schema is not None:
        annotation = table_type(spec.schema)
    elif annotation is Any and not spec.required:
        annotation = type(spec.default)
    # The annotation goes to pydantic untouched: its metadata may be a validator, and where
    # that validator sits relative to `| None` changes what it checks.
    return ParamDecl(name, annotation, spec.default, spec.field_info, spec.required, spec.shared_key, spec.on_invalid,
                     schema=spec.schema, seeded_from=spec.seeded_from, allow_override=spec.allow_override)


def harvest(
    fn: Callable, outputs: tuple[str, ...] | None = None
) -> tuple[tuple[Input, ...], tuple[ParamDecl, ...], tuple[Output, ...]]:
    """Read a function's inputs, params and outputs from its signature.

    - `x: float` is a required input; `x: float | None` an optional one;
      `x: float = missing_as(0.0)` fills nulls with `0.0`.
    - `x: float = param(...)` is a param.
    - `outputs` defaults to `(fn.__name__,)`. Several outputs need a
      `tuple[...]` or `NamedTuple` return annotation of the same length.

    Examples
    --------
    ```python
    inputs, params, outs = harvest(cap_by_income)
    ```
    """
    try:
        sig = inspect.signature(fn, eval_str=True)
        for p in (*sig.parameters.values(), sig.return_annotation):
            decimal_info(getattr(p, "annotation", p))
    except (TypeError, ValueError) as e:
        raise IRError(f"{fn.__qualname__}: {e}") from None
    inputs: list[Input] = []
    params: list[ParamDecl] = []
    for name, p in sig.parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            raise IRError(f"{fn.__qualname__}: *args/**kwargs can't be step inputs; inputs are wired by name")
        ann = Any if p.annotation is _EMPTY else p.annotation
        d = p.default
        if isinstance(d, ParamSpec):
            params.append(param_decl(name, ann, d))
            continue
        ann = canonical(ann)
        if isinstance(d, MissingAs):
            inputs.append(Input(name, ann, NullPolicy.MISSING_AS, d.fill, arg=name))
        elif nullable(ann):
            inputs.append(Input(name, ann, NullPolicy.OPTIONAL, arg=name))
        elif d is not _EMPTY:
            # A bare default could mean a tunable knob or a fill for nulls; make the author say which.
            raise IRError(
                f"{fn.__qualname__}: parameter '{name}' has a bare default ({d!r}). "
                f"Use param({d!r}) for a tunable param or missing_as({d!r}) to fill nulls."
            )
        else:
            inputs.append(Input(name, ann, NullPolicy.REQUIRED, arg=name))
    ret = Any if sig.return_annotation is _EMPTY else unalias(sig.return_annotation)
    return tuple(inputs), tuple(params), _outputs(fn, outputs or (fn.__name__,), ret)


def call_with_defaults(fn: Callable, /, *args: Any, **kwargs: Any) -> Any:
    """Call `fn`, replacing any `param()`/`missing_as()` marker default it would receive with its value.

    Defaults of most types are already the value itself; `bool`, `None` and
    other types can't be, and `param(required=True)` has no value at all.

    Examples
    --------
    ```python
    def gate(x: float, on: bool = param(True)) -> float:
        return x if on else 0.0

    call_with_defaults(gate, 2.0)  # 2.0
    ```
    """
    sig = inspect.signature(fn)
    bound = sig.bind(*args, **kwargs)
    for name, p in sig.parameters.items():
        if name in bound.arguments or not is_plain_marker(p.default):
            continue
        if isinstance(p.default, ParamSpec) and p.default.required:
            raise TypeError(f"{fn.__qualname__}() missing required param '{name}'")
        bound.arguments[name] = p.default.default if isinstance(p.default, ParamSpec) else p.default.fill
    return fn(*bound.args, **bound.kwargs)
