"""The scorecard-only functions the IR calls: adjusting, constant and total points."""
from __future__ import annotations


def adjust(score, scale, offset):
    return score * scale + offset


def constant(score):
    return score


def total(row, params, consts):
    t = 0.0
    for v in row:
        t += v
    return (t,)
