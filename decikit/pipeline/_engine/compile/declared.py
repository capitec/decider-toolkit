"""Holding a step to the dict, TypedDict, list, `Struct` or `Columnar` output it declares.

A step returning tuples that a kernel stores is checked once, at compile time,
against the type numba inferred for its body. Every other step runs in Python
(no kernel stores a dict) and is checked by pydantic on every call.
"""
from __future__ import annotations

import typing
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
import typing_extensions as te
from numba.core import types
from pydantic import PydanticSchemaGenerationError, PydanticUserError, TypeAdapter, ValidationError

from decikit.pipeline._engine.codec import plain, throughout
from decikit.pipeline._engine.ir.decls import Output, base_annotation
from decikit.pipeline._engine.types import annotation_cache, columnar_item, item_schema, type_name
from decikit.types.decimal import amount_adapter, exact_amount
from decikit.types.nested import struct_item


def _bare(t: Any) -> bool:
    # Says nothing about its values: a plain `dict`, `list[dict]`, `dict[str, Any]`.
    origin, args = typing.get_origin(t), typing.get_args(t)
    if origin is dict:
        return len(args) < 2 or _bare(args[1])
    if origin is list:
        return not args or _bare(args[0])
    return t in (dict, list, Any, object)


def schema_of(annotation: Any) -> Any:
    """The type a step's output must have, or `None` when it declares no shape beyond `dict` / `list`.

    >>> schema_of(dict), schema_of(list[float])
    (None, list[float])
    """
    t = base_annotation(annotation)
    if (item := struct_item(t)) is not None:
        return item
    if (item := columnar_item(t)) is not None:
        return list[item]
    if te.is_typeddict(t) or (typing.get_origin(t) in (dict, list) and not _bare(t)):
        return t
    return None


@annotation_cache
def may_hold(annotation: Any, *, kind: type) -> bool:
    """Whether a value declared `annotation` may be a `kind` or have one inside it, as a bare `dict` or `Any` may."""
    seen, todo = [], [annotation]   # a list, as the `[int]` of `Callable[[int], str]` has no hash
    while todo:
        x = todo.pop()
        a = base_annotation(x)
        if x is None or a in (Any, object, dict, list, tuple) or isinstance(a, type) and issubclass(a, kind):
            return True
        if a in seen:   # one that holds itself is looked at once
            continue
        seen.append(a)
        if te.is_typeddict(a):
            todo += (t for _, t in item_schema(a))
        elif typing.get_origin(a) is not typing.Literal:
            todo += typing.get_args(a)
    return False


def is_untyped_container(annotation: Any) -> bool:
    """Whether the output is a plain `dict` or `list[dict]`, with no shape declared."""
    t = base_annotation(annotation)
    return (typing.get_origin(t) or t) in (dict, list) and _bare(t)


# Raw `lru_cache`, not `annotation_cache`: a step asks this on every call, and its key is hashed
# straight, a fifth of the cost; an annotation carrying unhashable metadata is built uncached.
@lru_cache(maxsize=256)
def _adapter(annotation: Any) -> TypeAdapter | None:
    t = schema_of(annotation)
    if t is None:
        return None
    try:
        return amount_adapter(list[typing.Optional[t]], exact_amount)
    except (PydanticUserError, PydanticSchemaGenerationError):
        return None  # a type pydantic has no schema for is left unchecked


def check_output(step: str, output: Output, values: list, rows: np.ndarray | None = None) -> list | None:
    """Raise a `ValueError` naming `step`, the output, the row and field if a stored value isn't the declared type.

    Strict: an int is a valid float, a str or bool is not. A `None` is a
    null, left to the output's null policy. `rows` maps positions in `values`
    to the frame rows a step ran on. Returns the values to store instead when
    they fit only with the numpy numbers in them as Python ones.
    """
    try:
        adapter = _adapter(output.annotation)
    except TypeError:
        adapter = _adapter.__wrapped__(output.annotation)
    if adapter is None:
        return None
    try:
        adapter.validate_python(values, strict=True)
        return None
    except ValidationError:
        pass
    values = [throughout(plain, x) for x in values]
    try:
        adapter.validate_python(values, strict=True)
        return values
    except ValidationError as e:
        err = e.errors(include_url=False)[0]
        row, *field = err["loc"]
        at = f" row {int(rows[row]) if rows is not None else row}"
        at += f", field {'.'.join(map(str, field))}" if field else ""
        raise ValueError(f"step {step}: output '{output.name}'{at}: {err['msg']} (got {err['input']!r}), "
                         f"declared {type_name(output.annotation)}") from None


def tuple_mismatch(output: Output, item: Any, parts: Sequence) -> str | None:
    """Why a tuple of numba types `parts` can't be one record of `item`, else `None`."""
    if len(parts) != len(item_schema(item)):
        return f"returns a tuple of {len(parts)} for output '{output.name}', declared {len(item_schema(item))} fields"
    for (name, t), part in zip(item_schema(item), parts):
        if not _fits(t, part):
            return f"returns {types.unliteral(part)} for field '{name}' of output '{output.name}', declared {type_name(t)}"
    return None


def _fits(t: Any, nb: Any) -> bool:
    # Whether a value numba typed `nb` can be a record field declared `t`.
    nb = types.unliteral(nb)
    t = base_annotation(t)
    if t is float:
        return isinstance(nb, (types.Float, types.Integer))
    if t is int:
        return isinstance(nb, types.Integer)
    if t is bool:
        return isinstance(nb, types.Boolean)
    return True
