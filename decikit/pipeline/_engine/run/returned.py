"""Holding a frame step to the types it declares: its body is free code, so the columns it returns are checked."""
from __future__ import annotations

from typing import Iterator

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary.dtypes import decimal_mantissa
from decikit.pipeline._engine.boundary.extract import extract_frame
from decikit.pipeline._engine.ir.decls import Input, NullPolicy, base_annotation, is_typed
from decikit.pipeline._engine.run.state import annotated_dtype, from_series, holds_no_type
from decikit.pipeline._engine.types import decimal_scale, type_name
from decikit.pipeline._engine.wiring.plan import Call, NodeVersion
from decikit.pipeline._engine.wiring.typed import fits, kind


def returned(call: Call, out: pl.DataFrame) -> Iterator[tuple[NodeVersion, np.ndarray, np.ndarray | None, pl.Series | None]]:
    """Each column `call` declares, as `(version, values, valid, series)`; `series` is `None` where they were converted."""
    if call.expected is None:   # once per plan: a record's run comes here too
        call.expected = tuple((pl.Decimal(38, scale) if (scale := decimal_scale(v.annotation)) is not None
                               else annotated_dtype(v.annotation), scale) for v in call.writes)
    for v, (dtype, scale) in zip(call.writes, call.expected):
        s = out[v.name]
        if (got := s.dtype) != dtype:
            wrong = f"frame step {call.node.origin.path} declares {v.name!r} as {type_name(v.annotation)} but returned {got}"
            if holds_no_type(got) and dtype is not None:
                s = s.cast(dtype)
            elif is_typed(base_annotation(v.annotation)):
                # A number is read as an input column's is, so it has the declared type or is refused.
                try:
                    column = extract_frame(s.to_frame(), [Input(v.name, v.annotation, NullPolicy.OPTIONAL)]).columns[v.name]
                except Exception as e:
                    e.add_note(wrong)
                    raise
                yield v, *column, None
                continue
            elif (k := kind(got)) is not None and not fits(k, kind(v.annotation)):
                raise TypeError(wrong)
        yield v, *from_series(s if scale is None else decimal_mantissa(s, scale)), s
