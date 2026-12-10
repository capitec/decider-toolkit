"""`Sink`: a growable buffer a compiled step's `Columnar[Item]` output drains into.

One row emits a variable number of items, which no fixed-stride kernel output
column can hold. `Sink` amortized-doubles a `(rows, n_fields)` float64 buffer and
an int64 twin of it (a float field reads the first, a bool or int field the
second, which keeps an int exact beyond 2**53) so every schema shares one
buffer shape instead of one generated per `Item`.
"""
from __future__ import annotations

import numpy as np
from numba import float64, int64, literal_unroll
from numba.experimental import jitclass

_SPEC = [("data", float64[:, :]), ("ints", int64[:, :]), ("length", int64)]


@jitclass(_SPEC)
class Sink:
    """A growable `(rows, n_fields)` float64 buffer and int64 twin; `push` amortized-doubles them.

    Examples
    --------
    ```python
    sink = Sink(capacity=4, n_fields=2)
    sink.push((1.5, 2))
    sink.data[: sink.length]
    ```
    """

    def __init__(self, capacity, n_fields):
        self.data = np.empty((max(capacity, 1), n_fields), np.float64)
        self.ints = np.empty((max(capacity, 1), n_fields), np.int64)
        self.length = 0

    def _grow(self):
        capacity = max(4, self.data.shape[0] * 2)
        grown = np.empty((capacity, self.data.shape[1]), np.float64)
        grown[: self.length] = self.data[: self.length]
        self.data = grown
        grown = np.empty((capacity, self.data.shape[1]), np.int64)
        grown[: self.length] = self.ints[: self.length]
        self.ints = grown

    def push(self, item):
        if self.length == self.data.shape[0]:
            self._grow()
        j = 0
        # `item`'s fields are a mix of float/int/bool: `literal_unroll` reads a fixed-size
        # heterogeneous tuple positionally, since numba has no runtime index into one.
        for x in literal_unroll(item):
            self.data[self.length, j] = x
            self.ints[self.length, j] = x
            j += 1
        self.length += 1


def items(sink: Sink, schema, lo: int, hi: int) -> list[dict]:
    """The `[lo, hi)` items of `sink` as dicts, each field read from the buffer its type keeps exact."""
    floats, ints = sink.data, sink.ints
    return [{name: float(floats[k, j]) if t is float else bool(ints[k, j]) if t is bool else int(ints[k, j])
             for j, (name, t) in enumerate(schema)} for k in range(lo, hi)]
