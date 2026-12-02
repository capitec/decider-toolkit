"""Internals the tree step shares: the walker, encoder, reference, splitter and route columns."""
import typing as t

from decikit.analytics.trees._condition import expr_condition
from decikit.analytics.trees._encode import encode, feature_kinds, kind_of
from decikit.analytics.trees._reference import reference
from decikit.analytics.trees._routes import Route, Visit, with_route_columns
from decikit.analytics.trees._split import DEFAULT_PART_OUTPUTS, split
from decikit.analytics.trees._walker import walk



def _ignore(locator: str) -> None:
    pass


def python_row(ref: t.Callable, columns: t.Sequence[tuple]) -> t.Callable:
    # String features need the raw strings, which a kernel never sees, so this
    # runs in Python in every mode (numba can't type it, so compiled modes fall
    # back to it). Like the kernel, it returns a string output as its index.
    # A list column's values are unhashable, so they are found by identity: `ref` returns the table's own objects.
    index = [None if c is None else (False, {v: k for k, v in enumerate(c)}) if isinstance(c, tuple)
             else (True, {id(v): k for k, v in enumerate(c.values)}) for _, _, c in columns]

    def indexed(row: tuple, params: t.Any, consts: tuple) -> tuple:
        out = ref(row, params, consts, _ignore)
        return tuple(v if m is None else -1 if v is None else m[1][id(v) if m[0] else v] for v, m in zip(out, index))

    # Kept to one call of a Python object, so numba fails typing it (a NumbaError, which falls back).
    def fn(row: tuple, params: t.Any, consts: tuple) -> tuple:
        return indexed(row, params, consts)

    return fn
