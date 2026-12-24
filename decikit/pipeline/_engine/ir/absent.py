"""A `NotRequired` key that a frame column holds as null, which a single record would not have."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, get_args, get_origin

import numpy as np
import typing_extensions as te

from decikit.pipeline._engine.ir.decls import base_annotation, nullable
from decikit.pipeline._engine.types import annotation_cache
from decikit.types.nested import struct_item


@annotation_cache
def has_optional_key(annotation: Any) -> bool:
    """Whether `annotation` is, or holds, a TypedDict with a `NotRequired` key."""
    # A TypedDict that holds itself is looked at once.
    seen, todo = set(), [annotation]
    while todo:
        a = todo.pop()
        if not te.is_typeddict(a):
            todo += get_args(a)
        elif a not in seen:
            hints, optional = _fields(a)
            if optional:
                return True
            seen.add(a)
            todo += hints.values()
    return False


@lru_cache(maxsize=256)
def _fields(typed_dict: Any) -> tuple[dict[str, Any], set[str]]:
    # Every key's type, and which keys are `NotRequired`.
    optional = set(typed_dict.__optional_keys__)
    # `__optional_keys__` misses a quoted annotation, which `from __future__ import annotations` makes of every one.
    for key, t in te.get_type_hints(typed_dict, include_extras=True).items():
        while (origin := get_origin(t)) in (te.Annotated, te.Required, te.NotRequired):
            if origin is not te.Annotated:
                (optional.add if origin is te.NotRequired else optional.discard)(key)
            t = get_args(t)[0]
    return te.get_type_hints(typed_dict), optional


@annotation_cache
def _parts(annotation: Any) -> tuple[Any, dict[str, Any], set[str]] | None:
    # The type of a list's items or a dict's values, a TypedDict's keys with their types, and those a null leaves out.
    # `None` when nothing in it can be left out. Kept per annotation: working it out is several us a value.
    if not has_optional_key(annotation):
        return None
    a = base_annotation(annotation)
    a = struct_item(a) or a
    if te.is_typeddict(a):
        hints, optional = _fields(a)
        return None, hints, {k for k in optional if not nullable(hints[k])}
    return (get_args(a)[-1], {}, set()) if get_origin(a) in (list, dict) else None


def without_absent(value: Any, annotation: Any) -> Any:
    """`value` with the null of every `NotRequired` key (not declared `| None`) removed, at any depth.

    Polars gives every struct the union of the keys its rows had, so a key one item left out reads back as null.
    """
    if not isinstance(value, (list, dict)) or (parts := _parts(annotation)) is None:
        return value
    item, hints, absent = parts
    if isinstance(value, list):
        return [without_absent(v, item) for v in value]
    return {k: without_absent(v, hints.get(k, item)) for k, v in value.items() if v is not None or k not in absent}


def without_absent_keys(values: np.ndarray, annotation: Any) -> np.ndarray:
    """`without_absent` on every row of a column; the array itself when `annotation` has no `NotRequired` key."""
    if values.dtype != object or not has_optional_key(annotation):
        return values
    # ponytail: done for each step that reads the column; keep the result per annotation if many read a big one.
    return np.fromiter((without_absent(x, annotation) for x in values), object, len(values))
