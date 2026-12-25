"""The Python decision-table matcher: the compiled matcher's twin, reporting every row it tries."""
from __future__ import annotations

import operator
import typing as t

from decikit.analytics.tables.schema import (
    AndExpression,
    BetweenExpression,
    BoundMode,
    EqExpression,
    InExpression,
    OrExpression,
)
from decikit.analytics.trees._walker import NULL_INT


def _num(v: t.Any, x: t.Any) -> t.Any:
    # The compiled matcher packs a float variable's row values (int, Decimal) as float64; compare them the same way.
    return float(v) if v is not None and isinstance(x, float) else v


def _holds(e: t.Any, rows: t.Any, r: int, values: dict[str, t.Any]) -> bool:
    # A comparison with a null is null in decikit 0.3, which never matches.
    if isinstance(e, AndExpression):
        return all(_holds(sub, rows, r, values) for sub in e.expressions)
    if isinstance(e, OrExpression):
        return any(_holds(sub, rows, r, values) for sub in e.expressions)
    x = values[e.variable]
    # A null float reaches the matcher as NaN and a null int as NULL_INT.
    if x is None or x != x or type(x) is int and x == NULL_INT:
        return False
    if isinstance(e, BetweenExpression):
        lo, hi = (_num(b, x) for b in rows.bands[id(e)][r])
        low, high = ((operator.ge, operator.lt) if e.mode is BoundMode.lower_inclusive else (operator.gt, operator.le))
        return (lo is None or low(x, lo)) and (hi is None or high(x, hi))
    if isinstance(e, EqExpression):
        v = _num(rows.data[r][e.value_column], x)
        return v is not None and x == v
    if isinstance(e, InExpression):
        return x in [_num(v, x) for v in rows.data[r][e.values_column] or () if v is not None]
    return bool(x)


def reference(expression: t.Any, names: t.Sequence[str], outputs: t.Sequence[str], default: t.Sequence[t.Any],
              table: t.Optional[str], rows: t.Any) -> t.Callable:
    """`reference(row, params, consts, visit)`: the table matched in Python, calling `visit(str(r))` per row tried.

    `rows` holds the inline rows' `Rows`, or `table` names the param they come
    from. Returns one value per output: the first matching row's, else the default.

    Examples
    --------
    ```python
    match = reference(expr, ["score"], ["band"], ["other"], None, rows)
    match((42.0,), (), (), print)    # prints "0", "1" and returns ("mid",)
    ```
    """
    def match(row: tuple, params: t.Any, consts: tuple, visit: t.Callable[[str], None]) -> tuple:
        values = dict(zip(names, row))
        packed = getattr(params, table) if table else rows
        for r, found in enumerate(packed.data):
            visit(str(r))
            if _holds(expression, packed, r, values):
                return tuple(found[c] for c in outputs)
        return tuple(default)

    return match
