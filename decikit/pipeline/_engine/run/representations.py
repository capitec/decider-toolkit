"""Compiled-value representations shared by every runner, so `Text`/`Columnar[Item]`
give the same value on every engine.
"""
from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import polars as pl

from decikit.pipeline._engine.ir.decls import Input, NullPolicy
from decikit.pipeline._engine.types import is_decimal, raw_values
from decikit.pipeline._engine.wiring.plan import NodeVersion
from decikit.types.text import Text

# A `bytes` object's own buffer, without the microsecond `np.ndarray.ctypes.data` costs.
_address = ctypes.pythonapi.PyBytes_AsString
_address.restype = ctypes.c_void_p
_address.argtypes = (ctypes.py_object,)


def despan(x: Any) -> Any:
    """Convert `Text` (or a list containing them) to `str | None` for user-facing output."""
    if isinstance(x, Text):
        return x.text
    if isinstance(x, list):
        return [v.text if isinstance(v, Text) else v for v in x]
    return x


def span_objects(values: np.ndarray, fill: str | None = None, missing: np.ndarray | None = None) -> np.ndarray:
    """`values` as `Text` objects, `fill` on the rows `missing` marks.

    Filled element by element: a `Text` has `__len__` and `__getitem__`, so numpy
    would read a bare one as a sequence.
    """
    out = np.fromiter(map(Text, values), object, len(values))
    if missing is not None:
        filled = Text(fill)
        for i in np.flatnonzero(missing):
            out[i] = filled
    return out


def spans(x: np.ndarray, alive: list, source: pl.Series | None) -> np.ndarray:
    """Strings as `(address, byte length)` spans into Arrow memory, -1 for a null; zero-copy where it can."""
    if len(x) <= 32:
        # A few records (a record's run): borrowing each value's own bytes beats building a frame to export.
        return _borrowed(x, alive)
    from decikit.pipeline._engine.boundary.extract import extract_frame

    # The input frame's own column when it holds these values, else a copy (an override, a row subset).
    if source is None or source.dtype != pl.String:
        source = pl.Series(x.tolist(), dtype=pl.String)
    extracted = extract_frame(source.to_frame("s"), [Input("s", bytes, NullPolicy.OPTIONAL)])
    alive.append(extracted.kernel_frame)
    return extracted.columns["s"].values


def _borrowed(x: np.ndarray, alive: list) -> np.ndarray:
    # The spans point into the `bytes` objects `kept` holds, so it goes in `alive`
    # with them: dropping it while a kernel still reads the spans is a dangling pointer.
    kept: list[bytes] = []
    flat: list[int] = []
    for s in x.tolist():
        if s is None:
            flat += (0, -1)
            continue
        b = str.encode(s)   # unbound: a non-str value is the TypeError the caller names
        kept.append(b)
        flat += (_address(b), len(b))
    alive.append(kept)
    return np.array(flat, np.int64).reshape(len(x), 2)


def stored_as(version: NodeVersion, source: NodeVersion, values: np.ndarray,
              valid: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """`source`'s values and mask as `version`, which a branch or loop copies them into, stores them.

    A Decimal is stored as its int64 mantissa, but a source nothing wrote
    reads as null objects, and one nothing declares (a frame step's column)
    holds amounts.
    """
    if not is_decimal(version.annotation) or (values.dtype != object and is_decimal(source.annotation)):
        return values, valid
    if valid is not None and not valid.any():
        return np.zeros(len(values), np.int64), valid
    amounts = values if valid is None else np.where(valid, values, None)
    try:
        raw = raw_values(version.annotation, amounts.tolist())
    except Exception as e:
        e.add_note(f"in {version.producer}, storing the '{version.name}' of {source.producer} as a Decimal")
        raise
    return np.array([0 if x is None else x for x in raw], np.int64), valid
