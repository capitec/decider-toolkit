"""The cached numba loops over a column's strings through the shim's accessor."""
from __future__ import annotations

from numba import njit

from decikit.types.numba_intrinsics import call_get_string


@njit(cache=True)
def string_lengths(get_string_addr, view_addr, n, out):
    """Every row's byte length through `sm_get_string`, -1 for a null."""
    for i in range(n):
        _, ln = call_get_string(get_string_addr, view_addr, i)
        out[i] = ln


@njit(cache=True)
def string_spans(get_string_addr, view_addr, at, n, out):
    """`n` values from `at` as `(address, byte length)` pairs in `out`, length -1 for a null."""
    for i in range(n):
        addr, ln = call_get_string(get_string_addr, view_addr, at + i)
        out[i, 0] = addr
        out[i, 1] = ln
