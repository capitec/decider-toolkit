"""What scorecards share: the functions the IR calls, plain numeric Python that numba also compiles."""
from __future__ import annotations

import numpy as np
from numba.extending import register_jitable


@register_jitable
def _points(x, nb, vals, items, item_bin, on_nan):
    # vals: nb lower bounds, nb upper bounds, nb bound-bin points, one points
    # per values bin, then the points for a null and the default points. A NaN bound is no bound.
    # on_nan is the message a NaN input raises, or "" for it to score as a null does.
    if x is None:
        return vals[-2]
    if x != x:
        if on_nan:
            raise ValueError(on_nan)
        return vals[-2]
    for k in range(len(items)):
        if x == items[k]:
            return vals[3 * nb + item_bin[k]]
    for i in range(nb):
        lo, hi = vals[i], vals[nb + i]
        # `not x <= lo` rather than `x > lo`: a NaN lower bound is no bound.
        if not x <= lo and (hi != hi or x <= hi):
            return vals[2 * nb + i]
    return vals[-1]


def score_bins(row, params, consts):
    nb, vals, items, item_bin, on_nan = consts
    return (_points(row[0], nb, vals, items, item_bin, on_nan),)


def score_bins_tuned(row, params, consts):
    # A separate function because numba can't index an empty params tuple.
    nb, vals, items, item_bin, on_nan, slots = consts
    vals = vals.copy()
    for j in range(len(slots)):
        if slots[j] >= 0:
            vals[j] = params[slots[j]]
    return (_points(row[0], nb, vals, items, item_bin, on_nan),)


def score_levels(row, params, consts):
    # Text levels run in Python, row by row. A bool is the level a Boolean column casts to: "true" or "false".
    x = row[0]
    if isinstance(x, (bool, np.bool_)):
        nb, vals, items, *rest = consts
        level = str(x).lower()
        if nb and level not in items:
            # In no text level, it is the 1 or 0 an interval holds.
            x, consts = float(x), (nb, vals, items[:0], *rest)
        else:
            x = level
    return (score_bins_tuned if params else score_bins)((x,), params, consts)


def adjust(score, scale, offset):
    return score * scale + offset


def constant(score):
    return score


def total(row, params, consts):
    t = 0.0
    for v in row:
        t += v
    return (t,)
