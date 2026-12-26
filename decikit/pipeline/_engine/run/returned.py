"""Holding a frame step to the types it declares: its body is free code, so the columns it returns are checked."""
from __future__ import annotations

from typing import Any, Iterator, get_args, get_origin

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary.convert import from_series, in_rows, refuse, rule_for, series_of
from decikit.pipeline._engine.ir.decls import base_annotation, nullable
from decikit.pipeline._engine.run.state import annotated_dtype, holds_no_type
from decikit.pipeline._engine.types import type_name
from decikit.pipeline._engine.wiring.plan import Call, NodeVersion
from decikit.pipeline._engine.wiring.typed import fits, kind


def returned(call: Call, out: pl.DataFrame) -> Iterator[tuple[NodeVersion, np.ndarray, np.ndarray | None, pl.Series | None]]:
    """Each column `call` declares, as `(version, values, valid, series)`; `series` is `None` where it has other values."""
    path = call.node.origin.path
    if call.expected is None:   # once per plan: a record's run comes here too
        call.expected = tuple((annotated_dtype(v.annotation), rule_for(v.annotation)) for v in call.writes)
    for v, (dtype, rule) in zip(call.writes, call.expected):
        s, subject = out[v.name], in_rows(f"frame step {path} column {v.name!r}", out.height)
        if dtype is not None and holds_no_type(s.dtype):
            s = s.cast(dtype)
        got = s.dtype
        if got != dtype:
            if rule.dtype == object and rule.takes is None and (k := kind(got)) is not None and not fits(k, kind(v.annotation)):
                raise TypeError(f"frame step {path} declares {v.name!r} as {type_name(v.annotation)} but returned {got}{_as_list(got, v.annotation)}")
            if rule.scale is not None and not (got.is_integer() or got == pl.Decimal) and s.null_count() < len(s):
                # As from a Python step: code says how an amount is rounded, by returning one.
                row = s.is_not_null().arg_true()[0]
                raise refuse(subject(row), rule, s[row])
        stored = series_of(s, rule, subject)
        yield v, *from_series(stored, rule.optional), s if got == dtype else None if rule.scale is not None else stored


def _as_list(got: pl.DataType, annotation: Any) -> str:
    # A list column declared as another sequence type, `Sequence[int]` say.
    declared = base_annotation(annotation)
    origin = get_origin(declared) or declared
    if not (isinstance(got, (pl.List, pl.Array)) and isinstance(origin, type) and origin is not list
            and (origin is tuple or issubclass(list, origin))):
        return ""
    args = get_args(declared)
    return f"; write {type_name(list[args[0]] if args else list)}{' | None' if nullable(annotation) else ''}"
