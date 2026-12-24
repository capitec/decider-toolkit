from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

# Candidate cuts the solver chooses from: the quantiles of this many equal-frequency pre-bins.
N_PRE_BINS = 20

MonotonicTrend = Literal["ascending", "descending", "concave", "convex", "peak", "valley"]


@dataclass(frozen=True, slots=True)
class OptimalBinning:
    """
    Method object for constrained optimal binning.

    The bins maximise the Information Value against the target, subject to the
    constraints set here: the shape of the event rate across bins, the number and
    size of bins, the events and non-events per bin, and how different neighbouring
    bins must be. Every field has a default, so only the ones that matter need
    setting. Solving needs the optional ``ortools`` package
    (``pip install "decikit[binning]"``).

    Parameters
    ----------
    monotonic_trend : str | None, default=None
        Shape the event rate must follow across bins: ``"ascending"``,
        ``"descending"``, ``"concave"``, ``"convex"``, ``"peak"`` or ``"valley"``.
        ``None`` imposes no shape.
    min_n_bins : int | None, default=None
        Smallest number of bins.
    max_n_bins : int | None, default=None
        Largest number of bins.
    min_bin_size : int | None, default=None
        Smallest number of records in a bin.
    max_bin_size : int | None, default=None
        Largest number of records in a bin.
    min_bin_n_event : int | None, default=None
        Smallest number of bads (target = 1) in a bin.
    max_bin_n_event : int | None, default=None
        Largest number of bads in a bin.
    min_bin_n_nonevent : int | None, default=None
        Smallest number of goods (target = 0) in a bin.
    max_bin_n_nonevent : int | None, default=None
        Largest number of goods in a bin.
    min_event_rate_diff : float, default=0
        Minimum bad-rate difference between neighbouring bins. ``0`` applies none.
    max_p_value : float | None, default=None
        Neighbouring bins whose bad rates are not distinguishable at this p-value
        (a two-proportion z-test) are merged.
    max_p_value_policy : {"consecutive", "all"}, default="consecutive"
        ``"consecutive"`` tests adjacent bins only, ``"all"`` tests every pair.
    gamma : float, default=0.01
        Penalty against one bin dominating in size. Larger values favour more
        balanced bins; ``0`` disables it.
    time_limit : int, default=100
        Solver time limit in seconds; the best solution found so far is returned.
    minimise_bins : bool, default=False
        Prefer the fewest bins among the solutions with the best Information Value.

    Notes
    -----
    The candidate cuts are the quantiles of 20 equal-frequency pre-bins. A
    categorical feature is binned by ordering its levels by bad rate and solving on
    that order, so each bin is a group of levels with similar bad rates. Rows whose
    target is missing are left out, as in ``bin_table``. A weight is a count: the
    size, bad and good limits compare sums of weights, so a row of weight 2 counts as
    two rows. A level with no known outcome (every target missing or weight 0) is in
    no bin, so ``apply_bins`` sends it to the missing bin like a level not seen when
    fitting.

    Changed from Credit Crate: was ``CPBinningConfig``. Field names follow
    optbinning. ``show_logs``, ``user_splits_fixed`` (use ``ManualBinning``) and the
    ``*_heuristic`` trends are dropped, and ``max_p_value`` and
    ``min_event_rate_diff``, which raised an error there, now work.

    Examples
    --------
    >>> bins = fit_bins(df["income"], df["bad"], method=OptimalBinning(monotonic_trend="descending", max_n_bins=5))
    """

    monotonic_trend: MonotonicTrend | None = None
    min_n_bins: int | None = None
    max_n_bins: int | None = None
    min_bin_size: int | None = None
    max_bin_size: int | None = None
    min_bin_n_event: int | None = None
    max_bin_n_event: int | None = None
    min_bin_n_nonevent: int | None = None
    max_bin_n_nonevent: int | None = None
    min_event_rate_diff: float = 0
    max_p_value: float | None = None
    max_p_value_policy: Literal["consecutive", "all"] = "consecutive"
    gamma: float = 0.01
    time_limit: int = 100
    minimise_bins: bool = False

    def _cuts(self, values: pl.Series, target: pl.Series | None, weight: pl.Series | None) -> list[float]:
        from decikit.analytics.binning._methods._cp import _CPBinning

        if target is None:
            raise ValueError("OptimalBinning fits bins against the target; pass target=")
        cuts = _CPBinning(self).fit(values.to_numpy().astype(float), target.to_numpy().astype(float),
                                    None if weight is None else weight.to_numpy().astype(float), N_PRE_BINS)
        if values.dtype.is_integer():
            cuts = [int(c) if float(c).is_integer() else c for c in cuts]
        return list(cuts)

    def _groups(self, levels: pl.Series, target: pl.Series | None, weight: pl.Series | None) -> list[list]:
        if target is None:
            raise ValueError("OptimalBinning fits bins against the target; pass target=")
        # Float64, because a sum in an integer weight's own dtype can wrap.
        w = pl.Series("w", np.ones(len(levels))) if weight is None else weight.cast(pl.Float64).alias("w")
        labelled = (pl.col("target") == 0) | (pl.col("target") == 1)
        # A level with no known outcome has no bad rate to order it by, so it goes in no group.
        data = (pl.DataFrame({"level": levels, "target": target.cast(pl.Float64), "w": w})
                .filter(labelled)
                .filter(pl.col("w").sum().over("level") > 0))
        rates = (data.group_by("level")
                 .agg(rate=(pl.col("target") * pl.col("w")).sum() / pl.col("w").sum())
                 .sort("rate", "level"))
        # With no known outcome at all, every level shares one group (WOE 0).
        order = rates["level"].to_list() or levels.unique().sort().to_list()
        rank = {level: i for i, level in enumerate(order)}
        ranked = pl.Series(levels.name, [rank[v] for v in data["level"].to_list()], dtype=pl.Int64)
        cuts = self._cuts(ranked, data["target"], data["w"])
        edges = [-1, *[int(c) for c in cuts], len(order) - 1]
        return [order[lo + 1: hi + 1] for lo, hi in zip(edges, edges[1:]) if hi > lo]
