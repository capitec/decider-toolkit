"""The cached numba loops over a column's strings through the shim's accessor."""
from __future__ import annotations

from decikit.types.numba_intrinsics import call_get_string
from decikit.pipeline._engine.compile.disk_cache import cached_njit


@cached_njit()
def string_spans(get_string_addr, view_addr, at, n, out):
    """`n` values from `at` as `(address, byte length)` pairs in `out`, length -1 for a null."""
    for i in range(n):
        addr, ln = call_get_string(get_string_addr, view_addr, at + i)
        out[i, 0] = addr
        out[i, 1] = ln
