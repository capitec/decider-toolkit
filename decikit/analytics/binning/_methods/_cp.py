"""Constraint-programming optimal binning (optbinning's CP formulation on ortools CP-SAT)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from decikit._utils.optional_imports import wrap_import_errors

if TYPE_CHECKING:
    from decikit.analytics.binning._methods._optimal import OptimalBinning

# Scale for the integer model data (CP-SAT needs integer coefficients).
_M = int(1e6)


def _merge_pure(
    split_points: np.ndarray, n_event: np.ndarray, n_nonevent: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge pre-bins holding a single class into a neighbour, so no records are lost."""
    splits = list(split_points)
    e = list(n_event)
    ne = list(n_nonevent)
    while len(e) > 1:
        k = next((i for i in range(len(e)) if e[i] == 0 or ne[i] == 0), None)
        if k is None:
            break
        # Drop the split between the pure bin and its neighbour (the next one, else the previous).
        other = k + 1 if k < len(e) - 1 else k - 1
        lo = min(k, other)
        e[lo] += e[lo + 1]
        ne[lo] += ne[lo + 1]
        del e[lo + 1], ne[lo + 1], splits[lo]
    return np.asarray(splits, dtype=float), np.asarray(e, dtype=float), np.asarray(ne, dtype=float)


def _p_value(e1: float, ne1: float, e2: float, ne2: float) -> float:
    """Two-sided p-value of the two-proportion z-test on the event rates of two bins."""
    n1, n2 = e1 + ne1, e2 + ne2
    p = (e1 + e2) / (n1 + n2)
    var = p * (1 - p) * (1 / n1 + 1 / n2)
    if var <= 0:  # both bins are pure in the same class: indistinguishable
        return 1.0
    z = (e1 / n1 - e2 / n2) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def _jeffrey(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return (p - q) * np.log(np.clip(p / q, 1e-16, None))


def _violations(n, E, NE, D_rate, cfg):
    """Pairs of candidate bins ((end, start), (end, start)) that may not both be chosen."""
    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    check_p = cfg.max_p_value is not None
    check_diff = cfg.min_event_rate_diff > 0
    if not (check_p or check_diff):
        return pairs
    all_pairs = check_p and cfg.max_p_value_policy == "all"
    for i in range(n - 1):
        for r in range(i + 1):
            for j in range(i + 1, n):
                for k in range(i + 1, j + 1):
                    adjacent = k == i + 1
                    bad = False
                    if check_p and (adjacent or all_pairs):
                        bad = _p_value(E[i][r], NE[i][r], E[j][k], NE[j][k]) > cfg.max_p_value
                    if not bad and check_diff and adjacent:
                        bad = abs(D_rate[i][r] - D_rate[j][k]) < cfg.min_event_rate_diff
                    if bad:
                        pairs.append(((i, r), (j, k)))
    return pairs


class _CPBinning:
    def __init__(self, method: OptimalBinning) -> None:
        self.cfg = method

    def fit(self, x: np.ndarray, y: np.ndarray, w: np.ndarray | None, n_pre_bins: int) -> list[float]:
        y = np.asarray(y, dtype=float)
        labelled = (y == 0) | (y == 1)
        x, y = np.asarray(x, dtype=float)[labelled], y[labelled]
        if len(x) == 0 or len(np.unique(y)) < 2:
            return []
        weights = np.ones(len(x)) if w is None else np.asarray(w, dtype=float)[labelled]

        # Pre-bin edges are unweighted quantiles of x, even when weights are given.
        split_points = np.unique(np.quantile(x, np.linspace(0, 1, n_pre_bins + 1)[1:-1]))
        # Right-closed (a, b] pre-bins.
        idx = np.digitize(x, split_points, right=True)
        n = len(split_points) + 1
        is_event = y == 1
        n_event = np.bincount(idx, weights=weights * is_event, minlength=n)
        n_nonevent = np.bincount(idx, weights=weights * ~is_event, minlength=n)

        split_points, n_event, n_nonevent = _merge_pure(split_points, n_event, n_nonevent)
        if len(n_event) < 2:
            return []

        with wrap_import_errors():
            from ortools.sat.python import cp_model

        solution = self._solve(cp_model, n_event, n_nonevent)
        return [float(v) for v in split_points[solution[:-1]]]

    def _solve(self, cp_model, n_event: np.ndarray, n_nonevent: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        n = len(n_event)
        cum_e = np.concatenate([[0.0], np.cumsum(n_event)])
        cum_ne = np.concatenate([[0.0], np.cumsum(n_nonevent)])
        t_event, t_nonevent = cum_e[-1], cum_ne[-1]

        # Row i holds candidate bins ending at pre-bin i; entry r is the bin r..i.
        E = [cum_e[i + 1] - cum_e[: i + 1] for i in range(n)]
        NE = [cum_ne[i + 1] - cum_ne[: i + 1] for i in range(n)]
        rate = [E[i] / (E[i] + NE[i]) for i in range(n)]
        D = [(rate[i] * _M).astype(np.int64).tolist() for i in range(n)]
        V = [(_jeffrey(E[i] / t_event, NE[i] / t_nonevent) * _M).astype(np.int64).tolist() for i in range(n)]
        N = [E[i] + NE[i] for i in range(n)]

        model = cp_model.CpModel()
        x = {(i, j): model.NewBoolVar(f"x[{i}, {j}]") for i in range(n) for j in range(i + 1)}

        def chosen(i, table):
            # The table's entry for the bin ending at i (0 when i is not a bin end).
            row = table[i]
            return sum((row[j] - row[j + 1]) * x[i, j] for j in range(i)) + row[i] * x[i, i]

        iv_expr = sum(
            V[i][i] * x[i, i] + sum((V[i][j] - V[i][j + 1]) * x[i, j] for j in range(i)) for i in range(n)
        )
        n_bins = sum(x[i, i] for i in range(n))

        if cfg.gamma:
            total = t_event + t_nonevent
            # Fractional sizes are counted in units of 1 / scale, so the IV is scaled to match.
            whole = all((row == np.rint(row)).all() for row in N)
            scale = 1 if whole else max(1, int(_M / max(total, 1)))
            sizes = [np.rint(row * scale).astype(np.int64).tolist() for row in N]
            reg = int(np.ceil(_M * cfg.gamma / max(total, 1 / _M)))
            pmax = model.NewIntVar(0, sizes[-1][0], "pmax")
            pmin = model.NewIntVar(0, sizes[-1][0], "pmin")
            model.Maximize(scale * iv_expr - reg * (pmax - pmin))
        else:
            model.Maximize(iv_expr)

        for j in range(n):
            model.Add(sum(x[i, j] for i in range(j, n)) == 1)
        for i in range(n):
            for j in range(i):
                model.Add(x[i, j] - x[i, j + 1] <= 0)

        if cfg.min_n_bins is not None and cfg.max_n_bins is not None:
            d = model.NewIntVar(0, cfg.max_n_bins - cfg.min_n_bins, "n_bin_diff")
            model.Add(d + n_bins - cfg.max_n_bins == 0)
        elif cfg.min_n_bins is not None:
            model.Add(n_bins >= cfg.min_n_bins)
        elif cfg.max_n_bins is not None:
            model.Add(n_bins <= cfg.max_n_bins)

        for counts, lo, hi in (
            (N, cfg.min_bin_size, cfg.max_bin_size),
            (NE, cfg.min_bin_n_nonevent, cfg.max_bin_n_nonevent),
            (E, cfg.min_bin_n_event, cfg.max_bin_n_event),
        ):
            # Limits are whole numbers, so rounding a bin's total down for a minimum and up for a maximum
            # is exact; 1e-9 absorbs the float error of summing the weights.
            floor = [np.floor(row * (1 + 1e-9)).astype(np.int64).tolist() for row in counts]
            ceil = [np.ceil(row * (1 - 1e-9)).astype(np.int64).tolist() for row in counts]
            for i in range(n):
                if lo is not None:
                    model.Add(chosen(i, floor) >= lo * x[i, i])
                if hi is not None:
                    model.Add(chosen(i, ceil) <= hi * x[i, i])

        self._add_trend(model, n, x, lambda i: chosen(i, D))

        if cfg.gamma:
            for i in range(n):
                s = chosen(i, sizes)
                model.Add(pmin <= sizes[-1][0] * (1 - x[i, i]) + s)
                model.Add(pmax >= s)
            model.Add(pmin <= pmax)

        for (i, j), (z, l) in _violations(n, E, NE, rate, cfg):
            # Bin (j..i) is chosen when x[i, j] holds and j-1 is not in the same bin; likewise (l..z).
            cond = [x[z, l - 1].Not()]
            if j >= 1:
                cond.append(x[i, j - 1].Not())
            model.AddImplication(x[i, j], x[z, l].Not()).OnlyEnforceIf(cond)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = cfg.time_limit
        solver.parameters.num_workers = 1
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return self._single_bin(n)
        solution = np.array([solver.BooleanValue(x[i, i]) for i in range(n)], dtype=bool)

        if cfg.minimise_bins:
            # Floor the IV at the pass-1 optimum (net of the gamma penalty otherwise), then minimise bins.
            model.Add(iv_expr >= int(solver.Value(iv_expr)))
            model.Minimize(n_bins)
            solver = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = cfg.time_limit
            solver.parameters.num_workers = 1
            if solver.Solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                solution = np.array([solver.BooleanValue(x[i, i]) for i in range(n)], dtype=bool)
        return solution

    @staticmethod
    def _single_bin(n: int) -> np.ndarray:
        solution = np.zeros(n, dtype=bool)
        solution[-1] = True
        return solution

    def _add_trend(self, model, n, x, value) -> None:
        trend = self.cfg.monotonic_trend
        if trend is None:
            return
        R = [value(i) for i in range(n)]
        if trend == "ascending":
            for i in range(1, n):
                for z in range(i):
                    model.Add(R[z] - R[i] + _M * x[i, i] <= _M)
        elif trend == "descending":
            for i in range(1, n):
                for z in range(i):
                    model.Add(R[i] - R[z] + _M * x[z, z] <= _M)
        elif trend in ("concave", "convex"):
            sign = -1 if trend == "concave" else 1
            for i in range(2, n):
                for j in range(1, i):
                    for k in range(j):
                        model.Add(
                            sign * (R[i] - 2 * R[j] + R[k]) >= _M * (x[i, i] + x[j, j] + x[k, k] - 3)
                        )
        elif trend in ("peak", "valley"):
            # y[i] = 1 for bins up to the change point t.
            y = [model.NewBoolVar(f"y[{i}]") for i in range(n)]
            t = model.NewIntVar(0, n, "t")
            for i in range(n):
                model.Add(t >= i - n * (1 - y[i]))
                model.Add(t <= i + n * y[i])
            for i in range(1, n):
                for z in range(i):
                    # Peak: rising before the change point, falling after it; valley is the reverse.
                    a, b = (z, i) if trend == "peak" else (i, z)
                    model.Add(R[a] - R[b] + _M * (y[i] + y[z]) + _M * (1 - x[a, a]) >= 0)
                    model.Add(R[b] - R[a] + _M * (2 - y[i] - y[z]) + _M * (1 - x[b, b]) >= 0)
        else:
            raise ValueError(f"unknown monotonic_trend: {trend!r}")
