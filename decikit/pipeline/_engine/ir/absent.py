"""A `NotRequired` key that a frame column holds as null, which a single record would not have."""
from __future__ import annotations

import sys
from collections.abc import Iterable
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, TypeAliasType, get_args, get_origin

import numpy as np
import typing_extensions as te
from pydantic import TypeAdapter, ValidationError

from decikit.pipeline._engine.ir.decls import base_annotation, nullable
from decikit.pipeline._engine.types import annotation_cache
from decikit.types.nested import struct_item


@annotation_cache
def has_optional_key(annotation: Any) -> bool:
    """Whether `annotation` is, or holds, a TypedDict with a `NotRequired` key."""
    # A TypedDict or an alias that holds itself is looked at once.
    seen, todo = set(), [annotation]
    while todo:
        a = todo.pop()
        alias = isinstance(a, TypeAliasType)
        if not alias and not te.is_typeddict(a):
            todo += get_args(a)
        elif a not in seen:
            seen.add(a)
            hints, optional = ({}, ()) if alias else _fields(a)
            if optional:
                return True
            todo += [_aliased(a)] if alias else hints.values()
    return False


class _Unresolved(type):
    # An annotation may do anything with a name that does not resolve: `dt.date`, `Box[int]`, `Field(ge=0)`.
    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return cls

    def __call__(cls, *_: Any, **__: Any) -> Any:
        return cls

    __getitem__ = __call__


class _Unknown(metaclass=_Unresolved):
    pass


def _aliased(alias: TypeAliasType) -> Any:
    try:
        return alias.__value__
    except Exception:
        return _Unknown


def _hints(typed_dict: Any) -> dict[str, Any]:
    # Every key's type with its qualifiers. A name that does not resolve (imported only under `TYPE_CHECKING`) is
    # `_Unknown`: the step runs without it, and which keys are `NotRequired` does not depend on it.
    try:
        return te.get_type_hints(typed_dict, include_extras=True)
    except Exception:
        hints, names = {}, {typed_dict.__name__: typed_dict}
    module = getattr(sys.modules.get(typed_dict.__module__), "__dict__", {})
    for key, t in te.get_annotations(typed_dict, format=te.Format.FORWARDREF).items():
        one = SimpleNamespace(__annotations__={key: t})
        while key not in hints:
            try:
                hints |= te.get_type_hints(one, module, names, include_extras=True)
            except Exception as e:
                if isinstance(e, NameError) and e.name not in names:
                    names[e.name] = _Unknown
                else:
                    hints[key] = _Unknown
    return hints


@lru_cache(maxsize=256)
def _fields(typed_dict: Any) -> tuple[dict[str, Any], set[str]]:
    # Every key's type, and which keys are `NotRequired`.
    hints, optional = _hints(typed_dict), set(typed_dict.__optional_keys__)
    # `__optional_keys__` misses a quoted annotation, which `from __future__ import annotations` makes of every one.
    for key, t in hints.items():
        while (origin := get_origin(t)) in (te.Annotated, te.Required, te.NotRequired, te.ReadOnly):
            if origin in (te.Required, te.NotRequired):
                (optional.add if origin is te.NotRequired else optional.discard)(key)
            t = get_args(t)[0]
        hints[key] = t
    return hints, optional


def _takes_none(annotation: Any) -> bool:
    # Whether the output check lets a step return None for it: `Any`, an alias of `int | None`, a type it can't check.
    try:
        TypeAdapter(annotation).validate_python(None, strict=True)
    except ValidationError:
        return False
    except Exception:
        pass
    return True


@annotation_cache
def _parts(annotation: Any, *, returned: bool = False) -> tuple[Any, dict[str, Any], set[str]] | None:
    # The type of a list's items or a dict's values, a TypedDict's keys with their types, and those a null leaves out.
    # `None` when nothing in it can be left out. Kept per annotation: working it out is several us a value.
    if not has_optional_key(annotation):
        return None
    a = base_annotation(annotation)
    while isinstance(a, TypeAliasType):
        a = base_annotation(_aliased(a))
    a = struct_item(a) or a
    if te.is_typeddict(a):
        hints, optional = _fields(a)
        return None, hints, {k for k in optional if not nullable(hints[k]) and not (returned and _takes_none(hints[k]))}
    origin, items = get_origin(a), [t for t in get_args(a) if t is not ...]
    # A frame holds a tuple as a list, so its items must be of one type. A generic TypedDict is a dict by class only.
    one = not te.is_typeddict(origin) and (origin is not tuple or items == items[:1] * len(items))
    return (items[-1], {}, set()) if one and isinstance(origin, type) and issubclass(origin, Iterable) else None


def without_absent(value: Any, annotation: Any, returned: bool = False) -> Any:
    """`value` without the nulls under keys `annotation` declares `NotRequired` and not `| None`.

    Polars gives every struct the union of the keys its rows had, so a key one item left out reads back as null.
    With `returned`, for a value a step returned, a null the key's type allows (`Any`) is the step's own and stays.
    """
    if type(value) is tuple:
        return tuple(without_absent([*value], annotation, returned))
    if not isinstance(value, (list, dict)) or (parts := _parts(annotation, returned=returned)) is None:
        return value
    item, hints, absent = parts
    if isinstance(value, list):
        return [without_absent(v, item, returned) for v in value]
    return {k: without_absent(v, hints.get(k, item), returned) for k, v in value.items()
            if v is not None or k not in absent}


def without_absent_keys(values: np.ndarray, annotation: Any, returned: bool = False) -> np.ndarray:
    """`without_absent` on every row of a column; the array itself when `annotation` has no `NotRequired` key."""
    if values.dtype != object or not has_optional_key(annotation):
        return values
    # ponytail: done for each step that reads the column; keep the result per annotation if many read a big one.
    return np.fromiter((without_absent(x, annotation, returned) for x in values), object, len(values))
