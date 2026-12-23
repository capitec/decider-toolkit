from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

import decimal as stdlib
from typing import Annotated

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, TypeAdapter, create_model

from decikit.pipeline._engine.ir.decls import ParamDecl
from decikit.pipeline._engine.params.bundles import bundle_class
from decikit.exceptions import IRError, WiringError
from decikit.pipeline._engine.ir.decls import base_annotation, nullable
from decikit.pipeline._engine.types import decimal_info, to_raw_input


def type_name(annotation: Any) -> str:
    """A readable name for a param's annotation.

    >>> type_name(float), type_name(list[int])
    ('float', 'list[int]')
    """
    if (info := decimal_info(annotation)) is not None:
        return info.cls.__name__ if info.cls.__name__ == "Currency" and info.units is None else f"Decimal[{info.precision}, {info.scale}]"
    return annotation.__name__ if isinstance(annotation, type) else repr(annotation)


def record_shared_type(types: dict[str, tuple[Any, str]], decl: ParamDecl, path: str) -> None:
    """Record the type of a shared param in `types`; raise if another node declared it differently.

    Examples
    --------
    ```python
    types = {}
    record_shared_type(types, ParamDecl("base_rate", float, 5.0, shared_key="base_rate"), "term/cap")
    ```
    """
    seen_type, seen_path = types.setdefault(decl.shared_key, (decl.annotation, path))
    if seen_type != decl.annotation:
        raise IRError(
            f"shared param '{decl.shared_key}' is declared {type_name(seen_type)} by {seen_path} "
            f"and {type_name(decl.annotation)} by {path}"
        )


def merge_params(decls: Iterable[ParamDecl], where: str | None) -> tuple[ParamDecl, ...]:
    """One declaration per param name of one node, in the order first met; raise if two of a name disagree.

    A default given by one of them is the param's default, and each argument they feed is fed by it.

    Examples
    --------
    ```python
    low, high = (ParamDecl("level", float, 2.0, arg=a) for a in ("low", "high"))
    merge_params([low, high], "clip")   # (ParamDecl("level", float, 2.0, arg=("low", "high")),)
    ```
    """
    merged: dict[str, ParamDecl] = {}
    for d in decls:
        seen = merged.setdefault(d.name, d)
        if seen is not d:
            merged[d.name] = _merged(seen, d, f"{where}: param {d.name!r}")
    return tuple(merged.values())


def _merged(a: ParamDecl, b: ParamDecl, what: str) -> ParamDecl:
    if a.shared_key != b.shared_key:
        one, two = (f"shared.{d.shared_key}" if d.shared_key else "the step's own params" for d in (a, b))
        raise WiringError(f"{what} is read from {one} and from {two}; these are two values, so rename one")
    if a.annotation != b.annotation:
        raise WiringError(f"{what} is used as {type_name(a.annotation)} and as {type_name(b.annotation)}; "
                          "one param has one type, so split it into two")
    # By `repr` too, since a NaN default does not equal itself.
    if not (a.required or b.required or repr(a.default) == repr(b.default) or a.default == b.default):
        raise WiringError(f"{what} has two defaults, {a.default!r} and {b.default!r}; "
                          "give it one, or split it into two params")
    if (a.field_info, a.schema, a.on_invalid) != (b.field_info, b.schema, b.on_invalid):
        raise WiringError(f"{what} is declared twice with different bounds, columns or on_invalid; rename one")
    args = tuple(dict.fromkeys(a.args + b.args))
    return replace(b if a.required else a, arg=args if len(args) > 1 else args[0])


def _std(value: Any) -> Any:
    return stdlib.Decimal(value.raw).scaleb(-value.scale) if hasattr(value, "raw") and hasattr(value, "scale") else value


def _fits(scale: int) -> Any:
    def check(value: stdlib.Decimal) -> stdlib.Decimal:
        try:
            to_raw_input(value, scale)
        except OverflowError:
            raise ValueError(f"doesn't fit a Decimal's int64 at scale {scale}") from None
        return value

    return AfterValidator(check)


def _int64(value: Any) -> Any:
    if isinstance(value, int) and not -(1 << 63) <= value < 1 << 63:
        raise ValueError("doesn't fit in int64")
    return value


def tuned_type(annotation: Any) -> Any:
    """The type a param's value is validated and documented as.

    A Decimal param is a number or string pydantic reads as a `decimal.Decimal`
    (so `ge=` and `le=` work); only the bundle a step receives holds the int64.
    An int param, and a Decimal's mantissa at its scale, must fit an int64.
    """
    if (info := decimal_info(annotation)) is not None:
        checked = Annotated[stdlib.Decimal, BeforeValidator(_std), _fits(info.scale)]
        return checked | None if nullable(annotation) else checked
    if base_annotation(annotation) is int:
        return Annotated[annotation, AfterValidator(_int64)]
    return annotation


def _conversion(annotation: Any) -> Any:
    # A Decimal reaches a step as its int64, so no object crosses the dispatcher.
    if (info := decimal_info(annotation)) is not None:
        return lambda v: None if v is None else to_raw_input(v, info.scale)
    return None


def _placeholder(annotation: Any) -> Any:
    # A required param has no default, but the defaults bundle still needs a
    # value of the right type so a compiled kernel sees one signature.
    try:
        return tuned_type(annotation)()
    except (TypeError, ValueError):
        return None


def _field(decl: ParamDecl) -> Any:
    if decl.field_info is not None:
        return decl.field_info
    return Field() if decl.required else Field(decl.default)


class NodeParams:
    """The params of one node: its pydantic model, its bundle class and its bundle of defaults.

    The model covers the node's local params and the shared keys it uses, each
    under the param's own name, with the node's own bounds and defaults.

    Examples
    --------
    ```python
    node = NodeParams("term/cap_by_income", params)
    node.defaults.cap  # 48.0
    ```
    """

    __slots__ = ("path", "decls", "model", "bundle_type", "conversions", "defaults", "local_names")

    def __init__(self, path: str, decls: Iterable[ParamDecl]):
        self.path = path
        self.decls = tuple(decls)
        self.local_names = frozenset(d.name for d in self.decls if d.shared_key is None)
        fields = {d.name: (tuned_type(d.annotation), _field(d)) for d in self.decls}
        self.model = create_model(
            path, __config__=ConfigDict(extra="forbid", validate_default=True), **fields
        )
        self.bundle_type = bundle_class(tuple(fields))
        self.conversions = tuple(_conversion(d.annotation) for d in self.decls)
        self.defaults = self.bundle(
            _placeholder(d.annotation) if d.required
            else TypeAdapter(tuned_type(d.annotation)).validate_python(d.default)
            for d in self.decls
        )

    def bundle(self, values: Iterable[Any]) -> tuple:
        """`values`, in declaration order, as the namedtuple the node's function receives."""
        return self.bundle_type(*(v if c is None else c(v) for c, v in zip(self.conversions, values)))
