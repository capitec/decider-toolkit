"""How a value type becomes a numba type in a kernel.

A type that kernels hold in their own form (a `Decimal` is its int64, a `Text` a span) gets a branch
in `lower`, so the compiler asks `lower(annotation)` instead of naming the type.
"""
from __future__ import annotations

from typing import Any

from numba.core import types

from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.types import decimal_scale
from decikit.types.decimal._numba import DecimalType
from decikit.types.text._numba import SPAN


def lower(annotation: Any, optional: bool = False) -> Any | None:
    """The numba type a kernel holds `annotation` as, or `None` for a plain float, int or bool.

    `optional` when a null reaches the kernel as `None`.
    """
    if (scale := decimal_scale(annotation)) is not None:
        return types.Optional(DecimalType(scale)) if optional else DecimalType(scale)
    if base_annotation(annotation) is bytes:
        # A null span has length -1, so a text value is never an Optional.
        return SPAN
    return None
