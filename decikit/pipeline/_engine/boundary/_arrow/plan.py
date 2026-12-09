from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from decikit.pipeline._engine.ir.decls import FeatureKind
from decikit.pipeline._engine.boundary.errors import ArrowImportError, ArrowKindError  # noqa: F401  (re-exported)

F64, I64, BOOL, CODE, STR = (
    FeatureKind.F64, FeatureKind.I64, FeatureKind.BOOL, FeatureKind.CODE, FeatureKind.STR,
)


class FramePlan:
    """Everything about an import that depends only on the declared `(name, kind)` columns and the frame's column order.

    Slot `j` of kind `K` is the `j`-th input of kind `K`, in declaration order.
    A null reads as its kind's default: NaN, 0, False, -1 (CODE) or a null span (STR).

    Examples
    --------
    ```python
    plan = FramePlan([("income", FeatureKind.F64)], df.columns)
    ```
    """

    __slots__ = ("specs", "columns", "ncols", "names", "kinds", "slots", "child_idx",
                 "fill_f64", "fill_i64", "counts", "places", "addresses", "row_bytes")

    def __init__(self, inputs: Iterable[tuple[str, FeatureKind]], columns: Sequence[str]) -> None:
        specs = tuple((name, FeatureKind(kind)) for name, kind in inputs)
        self.specs = specs
        self.columns = tuple(columns)
        position = {name: k for k, name in enumerate(self.columns)}
        missing = [name for name, _ in specs if name not in position]
        if missing:
            raise KeyError(f"frame has no column(s) {missing!r}; it has {list(self.columns)!r}")
        n = len(specs)
        self.ncols = n
        self.names = tuple(name for name, _ in specs)
        self.kinds = np.array([int(kind) for _, kind in specs], dtype=np.int32)
        self.child_idx = np.array([position[name] for name, _ in specs], dtype=np.int32)
        counts = [0] * len(FeatureKind)
        self.slots = np.zeros(n, dtype=np.int32)
        # Never zero-length, so the address handed to C is a real allocation.
        self.fill_f64 = np.full(max(n, 1), np.nan, dtype=np.float64)
        self.fill_i64 = np.zeros(max(n, 1), dtype=np.int64)
        for c, (_, kind) in enumerate(specs):
            self.slots[c] = counts[kind]
            counts[kind] += 1
            if kind is CODE:
                self.fill_i64[c] = -1
        self.counts = tuple(counts)
        # The bytes a row takes in `FrameView.columns()`' buffer: values, then validity.
        self.row_bytes = 8 * counts[F64] + 8 * counts[I64] + 16 * counts[STR] + 4 * counts[CODE] + counts[BOOL] + n
        self.places = tuple((int(kind), int(self.slots[c])) for c, (_, kind) in enumerate(specs))
        # Taken once: `.ctypes.data` costs about a microsecond a call.
        self.addresses = tuple(a.ctypes.data for a in (self.kinds, self.slots, self.child_idx,
                                                      self.fill_f64, self.fill_i64))

    def __repr__(self) -> str:
        return f"FramePlan({list(zip(self.names, [FeatureKind(k).name for k in self.kinds]))})"
