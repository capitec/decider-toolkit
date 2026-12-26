"""A `NotRequired` key that a frame column holds as null, which a single record would not have."""
from __future__ import annotations

from functools import lru_cache
from types import NoneType, UnionType
from typing import Any, Literal, TypeVar, Union, get_args, get_origin

import typing_extensions as te

from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.types import annotation_cache, item_schema, plain_annotation, unalias


@annotation_cache
def has_optional_key(annotation: Any) -> bool:
    """Whether `annotation` is, or holds, a TypedDict with a `NotRequired` key."""
    # A TypedDict that holds itself is looked at once.
    seen, todo = set(), [annotation]
    while todo:
        a = todo.pop()
        if not te.is_typeddict(a):
            todo += get_args(a)
        elif a.__optional_keys__:
            return True
        elif a not in seen:
            seen.add(a)
            todo += (t for _, t in item_schema(a))
    return False


def _takes_none(annotation: Any) -> bool:
    t = unalias(plain_annotation(annotation))
    if get_origin(t) in (Union, UnionType):
        return any(map(_takes_none, get_args(t)))
    return t in (Any, object, None, NoneType) or isinstance(t, TypeVar) or get_origin(t) is Literal and None in get_args(t)


@lru_cache(maxsize=256)
def _fields(typed_dict: Any) -> dict[str, tuple[Any, bool]]:
    # Each key's type, and whether a null there can only mean that the key was left out.
    return {k: (t, k in typed_dict.__optional_keys__ and not _takes_none(t)) for k, t in item_schema(typed_dict)}


def without_absent(value: Any, annotation: Any) -> Any:
    """`value` with the null of every `NotRequired` key whose type has no `None` removed, at any depth.

    Polars gives every struct the union of the keys its rows had, so a key one item left out reads back as null.
    """
    # Asked of every such input of every record, so nothing is looked up that is not needed.
    a = annotation if te.is_typeddict(annotation) else base_annotation(annotation)
    if isinstance(value, list) and get_origin(a) is list:
        return [without_absent(v, get_args(a)[0]) for v in value]
    if isinstance(value, dict) and te.is_typeddict(a):
        fields = _fields(a)
        return {k: without_absent(v, fields[k][0]) if isinstance(v, (dict, list)) and k in fields else v
                for k, v in value.items() if not (v is None and k in fields and fields[k][1])}
    return value
