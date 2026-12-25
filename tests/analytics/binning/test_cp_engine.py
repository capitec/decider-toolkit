from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("ortools")

from decikit.analytics.binning._methods._cp import _CPBinning, _merge_pure  # noqa: E402
from decikit.analytics.binning._methods._optimal import OptimalBinning  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(1.5 * x + 0.5))).astype(float)
    return x, y


def _cuts(data, w=None, **kw):
    x, y = data
    return _CPBinning(OptimalBinning(time_limit=30, **kw)).fit(x, y, w, 20)


def _stats(data, cuts):
    x, y = data
    idx = np.digitize(x, cuts, right=True)
    k = len(cuts) + 1
    n = np.bincount(idx, minlength=k)
    e = np.bincount(idx, weights=y, minlength=k)
    return n, e, e / n


def test_cuts_ascending_within_range(data):
    cuts = _cuts(data)
    x, _ = data
    assert len(cuts) >= 1
    assert cuts == sorted(set(cuts))
    assert all(isinstance(c, float) for c in cuts)
    assert x.min() < cuts[0] and cuts[-1] < x.max()


def test_max_n_bins(data):
    assert len(_cuts(data, max_n_bins=3)) <= 2


def test_min_n_bins_and_max_n_bins(data):
    cuts = _cuts(data, min_n_bins=3, max_n_bins=4)
    assert 2 <= len(cuts) <= 3


def test_descending_trend(data):
    _, _, rate = _stats(data, _cuts(data, monotonic_trend="descending"))
    assert np.all(np.diff(rate) <= 1e-12)


def test_ascending_trend_on_reversed_data(data):
    x, y = data
    cuts = _CPBinning(OptimalBinning(monotonic_trend="ascending", time_limit=30)).fit(-x, y, None, 20)
    _, _, rate = _stats((-x, y), cuts)
    assert np.all(np.diff(rate) >= -1e-12)


@pytest.mark.parametrize("trend", ["concave", "convex", "peak", "valley"])
def test_shape_trends_solve(data, trend):
    cuts = _cuts(data, monotonic_trend=trend, max_n_bins=5)
    assert 0 <= len(cuts) <= 4


def test_min_bin_size(data):
    n, _, _ = _stats(data, _cuts(data, min_bin_size=300))
    assert n.min() >= 300


def test_max_bin_size_and_event_limits(data):
    cuts = _cuts(data, max_bin_size=600, min_bin_n_event=20, min_bin_n_nonevent=20)
    n, e, _ = _stats(data, cuts)
    assert n.max() <= 600
    assert e.min() >= 20
    assert (n - e).min() >= 20


def test_max_p_value_consecutive(data):
    x, y = data
    cuts = _cuts(data, max_p_value=0.05)
    n, e, _ = _stats(data, cuts)
    for i in range(len(n) - 1):
        assert _z_pvalue(e[i], n[i], e[i + 1], n[i + 1]) <= 0.05 + 1e-9


def test_max_p_value_all(data):
    cuts = _cuts(data, max_p_value=0.05, max_p_value_policy="all", max_n_bins=6)
    n, e, _ = _stats(data, cuts)
    for i in range(len(n)):
        for j in range(i + 1, len(n)):
            assert _z_pvalue(e[i], n[i], e[j], n[j]) <= 0.05 + 1e-9


def _z_pvalue(e1, n1, e2, n2):
    p = (e1 + e2) / (n1 + n2)
    z = (e1 / n1 - e2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return math.erfc(abs(z) / math.sqrt(2))


def test_min_event_rate_diff(data):
    cuts = _cuts(data, min_event_rate_diff=0.05)
    _, _, rate = _stats(data, cuts)
    assert len(cuts) >= 1
    assert np.all(np.abs(np.diff(rate)) >= 0.05 - 1e-9)


def _two_halves(bads_low, bads_high):
    """1000 rows at 0 and 1000 at 1, with this many bads out of every 10."""
    x = np.repeat([0.0, 1.0], 1000)
    y = np.concatenate([np.tile(np.arange(10) < bads, 100) for bads in (bads_low, bads_high)])
    return x, y.astype(float)


@pytest.mark.parametrize("weight", [None, 0.3])
@pytest.mark.parametrize("low, high, diff", [(6, 5, 0.1), (5, 6, 0.1), (3, 2, 0.1), (4, 2, 0.2), (7, 5, 0.2)])
def test_bins_exactly_min_event_rate_diff_apart_are_allowed(low, high, diff, weight):
    w = None if weight is None else np.full(2000, weight)
    assert _cuts(_two_halves(low, high), w, min_event_rate_diff=diff) == [0.0]


@pytest.mark.parametrize("low, high, diff", [(6, 5, 0.100001), (5, 5, 1e-12)])
def test_bins_closer_than_min_event_rate_diff_are_refused(low, high, diff):
    assert _cuts(_two_halves(low, high), min_n_bins=2, min_event_rate_diff=diff) == []


def test_equal_weights_match_unweighted(data):
    base = _cuts(data, max_n_bins=5)
    assert _cuts(data, w=np.full(len(data[0]), 2.0), max_n_bins=5) == base


def test_weights_with_a_small_total_fit(data):
    assert len(_cuts(data, w=np.full(len(data[0]), 1 / len(data[0])), max_n_bins=5)) >= 1


def test_weights_scale_size_constraints(data):
    cuts = _cuts(data, w=np.full(len(data[0]), 2.0), min_bin_size=1200)
    n, _, _ = _stats(data, cuts)
    assert len(cuts) >= 1
    assert 2 * n.min() >= 1200


def test_pure_pre_bins_are_merged_without_losing_records():
    splits, e, ne = _merge_pure(np.array([1.0, 2.0, 3.0, 4.0]), np.array([5, 0, 3, 4, 0]), np.array([0, 0, 2, 6, 7]))
    assert e.sum() == 12 and ne.sum() == 15
    assert len(splits) == len(e) - 1
    assert (e > 0).all() and (ne > 0).all()
    # all-one-class collapses to a single bin
    splits, e, _ = _merge_pure(np.array([1.0]), np.array([3, 4]), np.array([0, 0]))
    assert len(splits) == 0 and len(e) == 1


def test_lowest_values_all_bad_still_bins_every_record(data):
    x, y = data
    y = y.copy()
    y[x < np.quantile(x, 0.2)] = 1.0
    cuts = _CPBinning(OptimalBinning(time_limit=30)).fit(x, y, None, 20)
    n, e, _ = _stats((x, y), cuts)
    assert n.sum() == len(x)
    assert e.sum() == y.sum()


def test_minimise_bins_not_more_bins(data):
    assert len(_cuts(data, minimise_bins=True)) <= len(_cuts(data))


def test_infeasible_returns_single_bin(data):
    assert _cuts(data, min_bin_size=1500, min_n_bins=3) == []


def test_degenerate_inputs():
    engine = _CPBinning(OptimalBinning())
    assert engine.fit(np.array([]), np.array([]), None, 20) == []
    assert engine.fit(np.arange(50.0), np.zeros(50), None, 20) == []
    assert engine.fit(np.arange(50.0), np.ones(50), None, 20) == []
    assert engine.fit(np.ones(50), np.tile([0.0, 1.0], 25), None, 20) == []


@pytest.fixture(scope="module")
def heavy_zero():
    """Three in five records are 0, so one bin is always far larger than the rest."""
    rng = np.random.default_rng(0)
    x = np.where(rng.random(20_000) < 0.6, 0, rng.integers(1, 100, 20_000)).astype(float)
    return x, (rng.random(20_000) < 0.03 + 0.005 * x).astype(float)


@pytest.mark.parametrize("copies", [50, 5000])
def test_balance_penalty_does_not_grow_with_the_number_of_records(heavy_zero, copies):
    x, _ = heavy_zero
    assert _cuts(heavy_zero, w=np.full(len(x), float(copies))) == _cuts(heavy_zero)


def test_larger_gamma_gives_more_balanced_bins_on_a_large_sample(heavy_zero):
    w = np.full(len(heavy_zero[0]), 50.0)
    none, tiny, strong = (_cuts(heavy_zero, w=w, gamma=gamma) for gamma in (0, 1e-9, 2))
    assert tiny == none
    spreads = [np.ptp(_stats(heavy_zero, cuts)[0]) for cuts in (none, strong)]
    assert spreads[1] < spreads[0]
