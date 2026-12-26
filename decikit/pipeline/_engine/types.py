from __future__ import annotations

import sys
from enum import Enum
from functools import lru_cache, wraps
from types import NoneType, UnionType
from typing import Annotated, Any, Literal, NamedTuple, NewType, TypeAliasType, TypeVarTuple, Union, get_args, get_origin

import polars as pl
import typing_extensions as te

from decikit.exceptions import IRError
from decikit.types.measures import DecimalSpec
from decikit.types.nested import Columnar
from decikit.types.text import Text


class Representation(Enum):
    """Compiled storage representations available for semantic values."""

    SEMANTIC_STRING = "semantic_string"
    SEMANTIC_BYTES = "semantic_bytes"
    RAW_BYTES = "raw_bytes"


def plain_annotation(annotation: Any) -> Any:
    """`T` for an `Annotated[T, ...]`, else the annotation itself: what the engine runs.

    The metadata stays on the declaration, where tools read it.

    Examples
    --------
    ```python
    plain_annotation(Annotated[float, Percent()])   # float
    ```
    """
    return annotation.__origin__ if get_origin(annotation) is Annotated else annotation


def unalias(annotation: Any) -> Any:
    """The type a `NewType` or a `type X = ...` alias names, else the annotation itself.

    A generic alias has its arguments put in place: for `type Opt[T] = T | None`, `Opt[float]` is `float | None`.
    """
    while True:
        if isinstance(annotation, NewType):
            annotation = annotation.__supertype__
        elif isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif isinstance(alias := get_origin(annotation), TypeAliasType):
            # Python fills in type variables by the order they are first written in, so the alias's own go first.
            order = [x for p in alias.__type_params__ for x in (p if isinstance(p, TypeVarTuple) else (p,))]
            annotation = get_args(tuple[(*order, alias.__value__)][get_args(annotation)])[-1]
        else:
            return annotation


def canonical(annotation: Any) -> Any:
    """A declared type in the one form the engine reads: an alias as the type it names, a polars number as the Python
    number it is stored as, and `Optional[Annotated[T, M]]` as the equivalent `Annotated[T | None, M]`.

    Declarations are canonicalised once so that `plain_annotation` and
    `metadata_of` each need to look in one place.
    """
    annotation = unalias(annotation)
    if isinstance(annotation, (pl.DataType, pl.datatypes.DataTypeClass)):
        return python if (python := annotation.to_python()) in (float, int, bool) else annotation
    if get_origin(annotation) not in (Union, UnionType):
        return annotation
    args = tuple(map(unalias, get_args(annotation)))
    plain = tuple(map(plain_annotation, args))
    if plain == get_args(annotation):
        return annotation
    metadata = tuple(m for a in args if get_origin(a) is Annotated for m in a.__metadata__)
    return Annotated[(Union[plain], *metadata)] if metadata else Union[plain]


def type_name(annotation: Any) -> str:
    """How `annotation` is written in a signature, for a message or a params schema.

    >>> type_name(list[int] | None), type_name(Literal["low", "high"])
    ("list[int] | None", "Literal['low', 'high']")
    """
    if (info := decimal_info(annotation)) is not None:
        name = info.cls.__name__ if info.cls.__name__ == "Currency" else f"Decimal[{info.precision}, {info.scale}]"
        return f"{name} | None" if NoneType in get_args(plain_annotation(annotation)) else name
    annotation = plain_annotation(annotation)
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, UnionType):
        return " | ".join("None" if a is NoneType else type_name(a) for a in args)
    shown = ", ".join(map(repr if origin is Literal else type_name, args))
    name = getattr(origin or annotation, "__name__", None) or repr(annotation)
    return f"{name}[{shown}]" if args else name


def annotation_cache(fn):
    # A run asks these of the same annotations once per record, and they are pure. The key
    # is the plain type, so `Annotated` metadata a caller declared -- which may be a dict,
    # and unhashable -- never reaches a cache key.
    cached = lru_cache(maxsize=1024)(fn)

    @wraps(fn)
    def plain(annotation: Any, **kw: Any) -> Any:
        annotation = plain_annotation(annotation)
        try:
            return cached(annotation, **kw)
        except TypeError:
            # A param keeps the spelling it was declared with, so metadata a caller nested
            # inside `| None` can still reach here unhashable. The cache is an optimisation:
            # answer anyway.
            return fn(annotation, **kw)

    return plain


@annotation_cache
def columnar_item(annotation: Any) -> Any | None:
    """`Item` of a `Columnar[Item]` annotation, optional or not, else `None`."""
    if get_origin(annotation) is not Columnar and is_raw(annotation):
        annotation = raw_base(annotation)
    return get_args(annotation)[0] if get_origin(annotation) is Columnar else None


# Every run of a step reading `Columnar[Item]` or `Struct[Item]` asks for this; `get_type_hints` costs
# tens of microseconds.
@lru_cache(maxsize=None)
def item_schema(item: Any) -> tuple[tuple[str, Any], ...]:
    """`Item`'s fields in declaration order, as `(name, type)`: the one way to read them, each in its `canonical` form.

    Metadata is dropped, but for a Decimal's scale.
    """
    try:
        hints = te.get_type_hints(item, include_extras=True)
    except NameError as e:
        raise IRError(f"{type_name(item)}: the type of a field names {e.name!r}, which {item.__module__} does not have at "
                      "run time. Import it there, and not only under `if TYPE_CHECKING:`") from None
    return tuple((name, _field_type(t)) for name, t in hints.items())


def _field_type(t: Any) -> Any:
    while get_origin(inner := plain_annotation(t)) in (te.Required, te.NotRequired, te.ReadOnly):
        t = get_args(inner)[0]
    t = canonical(t)
    return t if is_decimal(t) else plain_annotation(t)


@annotation_cache
def is_raw(annotation: Any) -> bool:
    if annotation is Text or get_origin(annotation) is Columnar:
        return True
    return any(is_raw(arg) for arg in get_args(annotation) if arg is not type(None))


def text_as_str(annotation: Any) -> Any:
    # `Text` says how an input is read; a param or output holding one is the `str` it is.
    if annotation is Text:
        return str
    if get_origin(annotation) in (Union, UnionType) and Text in get_args(annotation):
        return Union[tuple(str if a is Text else a for a in get_args(annotation))]
    return annotation


@annotation_cache
def raw_base(annotation: Any) -> Any:
    if annotation is Text:
        return bytes
    args = [arg for arg in get_args(annotation) if arg is not type(None)]
    return raw_base(args[0]) if args and is_raw(args[0]) else annotation


@annotation_cache
def representation_for(annotation: Any, *, row: bool = False) -> Representation:
    args = [arg for arg in get_args(annotation) if arg is not type(None)]
    base = raw_base(args[0]) if len(args) == 1 else raw_base(annotation)
    if base is bytes:
        return Representation.RAW_BYTES if row or is_raw(annotation) else Representation.SEMANTIC_BYTES
    if base is str and not is_raw(annotation):
        return Representation.SEMANTIC_STRING
    raise TypeError(f"no representation for {annotation!r}")


class _NoDecimal:
    """Stands for Decimal until `decikit.types.decimal` is imported, so nothing is one."""


def _decimals() -> tuple[type, type]:
    # Whatever annotates a value with a Decimal has imported `decikit.types.decimal` already, and
    # importing it here would bring in numba, which `import decikit` must not.
    module = sys.modules.get("decikit.types.decimal")
    return (module.Decimal, module.Currency) if module is not None else (_NoDecimal, _NoDecimal)


class DecimalInfo(NamedTuple):
    """What an annotation says about a `Decimal` value: its class, int64 scale and display units."""

    cls: type
    scale: int
    units: str | None
    precision: int = 19


def decimal_info(annotation: Any) -> DecimalInfo | None:
    """The `DecimalInfo` of `Decimal[p, s]`, `Currency` or `Currency["R"]` (optional or not), else `None`.

    A bare `Decimal` has no scale and raises `TypeError`.

    Examples
    --------
    ```python
    decimal_info(Decimal[18, 2]).scale   # 2
    ```
    """
    try:
        return _decimal_info(annotation)
    except TypeError as e:
        if "unhashable" not in str(e):
            raise
        return _decimal_info.__wrapped__(annotation)


def _strip(annotation: Any) -> tuple[Any, DecimalSpec | None]:
    # The class under `Annotated[...]` and `| None`, and the DecimalSpec on the way.
    spec = None
    t = annotation
    for _ in range(3):
        t = unalias(t)
        if get_origin(t) is Annotated:
            spec = spec or next((m for m in t.__metadata__ if isinstance(m, DecimalSpec)), None)
            t = t.__origin__
        elif get_origin(t) in (Union, UnionType):
            args = [a for a in get_args(t) if a is not type(None)]
            if len(args) != 1:
                break
            t = args[0]
    return t, spec


def is_decimal(annotation: Any) -> bool:
    """Whether `annotation` is a Decimal or Currency, optional or not, with or without its scale.

    >>> is_decimal(int), is_decimal(Currency | None)
    (False, True)
    """
    try:
        return _is_decimal(annotation)
    except TypeError as e:
        if "unhashable" not in str(e):
            raise
        return _is_decimal.__wrapped__(annotation)


@lru_cache(maxsize=1024)
def _is_decimal(annotation: Any) -> bool:
    t, _ = _strip(annotation)
    return isinstance(t, type) and issubclass(t, _decimals()[0])


@lru_cache(maxsize=1024)
def _decimal_info(annotation: Any) -> DecimalInfo | None:
    t, spec = _strip(annotation)
    Decimal, Currency = _decimals()
    if not (isinstance(t, type) and issubclass(t, Decimal)):
        return None
    if spec is not None:
        return DecimalInfo(t, spec.scale, spec.units, spec.precision)
    if issubclass(t, Currency):
        return DecimalInfo(t, 4, None)
    raise TypeError("a Decimal annotation needs its precision and scale: write Decimal[18, 2], or use Currency")


def decimal_scale(annotation: Any) -> int | None:
    """The scale of a Decimal or Currency annotation, else `None`."""
    info = decimal_info(annotation)
    return None if info is None else info.scale


def decimal_boxer(annotation: Any) -> Any:
    """A function making the Python `Decimal` (or `Currency`) of a stored int64 for this annotation, else `None`."""
    info = decimal_info(annotation)
    if info is None:
        return None
    cls, scale, units, _ = info
    return lambda raw: cls.from_raw(raw, scale, units)


def to_raw(value: Any, scale: int) -> int:
    """The int64 a value is stored as at `scale`: a Decimal, int, float or str, rounded half-even.

    A step returning a float for a Decimal output is a `TypeError`, not a silent rounding.
    """
    Decimal = _decimals()[0]
    if isinstance(value, Decimal) or type(value) is int:
        return value.raw if getattr(value, "scale", None) == scale else Decimal(value, scale).raw
    raise TypeError(f"expected a Decimal or an int for a Decimal value, got {type(value).__name__}")


def to_raw_input(value: Any, scale: int) -> int:
    """`to_raw` for what a caller hands in: also a float, a str or a `decimal.Decimal`, by the construction rules."""
    Decimal = _decimals()[0]
    return to_raw(value, scale) if isinstance(value, (int, Decimal)) else Decimal(value, scale).raw
