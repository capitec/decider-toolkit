"""How a Python step sees a stored value and how what it returns is stored: one `Codec` per annotation.

A column holds a Decimal as its int64, a struct as a dict, a `Text` as a `str`. Every path that runs a
step in Python (the interpreter, a compiled unit's fallback) converts through the same codec, so they cannot
disagree. Both functions pass `None` through.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.types import (annotation_cache, columnar_item, decimal_info, item_schema,
                                            to_raw)
from decikit.types.nested import struct_item
from decikit.types.text import Text


class Codec(NamedTuple):
    """`decode` turns a stored value into what a step reads (`None` when it is read as stored); `encode`
    turns what a step returns into what is stored."""

    decode: Callable[[Any], Any] | None
    encode: Callable[[Any], Any]


def codec_for(annotation: Any) -> Codec:
    """The `Codec` of a value declared `annotation`.

    Examples
    --------
    ```python
    codec_for(Decimal[18, 2]).encode(Decimal(1, 2))   # 100
    ```
    """
    decode = None
    encode: Callable[[Any], Any] = plain
    if (info := decimal_info(annotation)) is not None:
        cls, scale, units, _ = info

        def decode(raw: Any) -> Any:
            return None if raw is None else cls.from_raw(raw, scale, units)

        def encode(x: Any) -> Any:
            return None if x is None else to_raw(plain(x), scale)
    elif (dicts := to_dicts(annotation)) is not None:
        def encode(x: Any) -> Any:
            return None if x is None else dicts(x)
    return Codec(decode, encode)


# Read by a caller, and by polars, as they are.
PLAIN_TYPES = frozenset((str, float, int, bool, type(None)))
_all_plain = PLAIN_TYPES.issuperset


def plain(x: Any) -> Any:
    """`x` as a caller reads it: a `Text` is its `str | None`, a numpy number its Python one.

    So is an array of no dimensions, which `np.where` and `np.select` make of one number.
    """
    if type(x) in PLAIN_TYPES:
        return x
    if isinstance(x, Text):
        return x.text
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]   # not `item()`, which reads a masked value as 0.0
    return x.item() if isinstance(x, np.generic) and x.dtype.kind in "biuf" else x


def throughout(f: Callable[[Any], Any], x: Any) -> Any:
    """`x` with `f` applied to every value in it that is not plain, at any depth; a NamedTuple stays one.

    A dict or a list of only plain values is not copied.

    Examples
    --------
    ```python
    throughout(plain, {"names": [Text("Ann")]})   # {"names": ["Ann"]}
    ```
    """
    if type(x) in PLAIN_TYPES:
        return x
    if isinstance(x, dict):
        return x if _all_plain(map(type, x.values())) else {k: throughout(f, v) for k, v in x.items()}
    if isinstance(x, list):
        return x if _all_plain(map(type, x)) else [throughout(f, v) for v in x]
    if isinstance(x, tuple):
        parts = [throughout(f, v) for v in x]
        return x._make(parts) if hasattr(x, "_make") else tuple(parts)
    return f(x)


@annotation_cache
def to_dicts(annotation: Any) -> Callable[[Any], Any] | None:
    """How a Python step's `Struct[Item]` or `Columnar[Item]` value becomes the dicts every engine stores; else `None`.

    A step may return a struct as a tuple of its fields and rows as a list of
    them; a kernel's output reads back as dicts, so the Python paths store the same.
    """
    t = base_annotation(annotation)
    item = struct_item(t) or columnar_item(t)
    if item is None:
        return None
    names = [name for name, _ in item_schema(item)]

    def record(x: Any) -> Any:
        if isinstance(x, np.void):  # a compiled body handing on a struct it read
            x = x.item()
        # Anything but a tuple of exactly the fields stays as returned, for the output check to refuse.
        return dict(zip(names, x)) if isinstance(x, (tuple, list)) and len(x) == len(names) else x

    return record if columnar_item(t) is None else lambda xs: [record(x) for x in xs]
