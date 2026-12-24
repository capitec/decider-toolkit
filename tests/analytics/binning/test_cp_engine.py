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


def _halved_bads(goods):
    """Twenty values of x, each with 5 bads of weight 0.5 (2.5 bads) and goods(i) goods of weight 1."""
    counts = [(i, 5, goods(i)) for i in range(20)]
    x = np.concatenate([np.full(e + ne, float(i)) for i, e, ne in counts])
    y = np.concatenate([np.repeat([1.0, 0.0], [e, ne]) for _, e, ne in counts])
    return x, y, np.where(y == 1, 0.5, 1.0)


def _weighted(x, y, w, cuts):
    idx = np.digitize(x, cuts, right=True)
    k = len(cuts) + 1
    return tuple(np.bincount(idx, weights=w * keep, minlength=k) for keep in (np.ones(len(x)), y, 1 - y))


def test_fractional_weights_reach_a_feasible_event_minimum():
    # Four values of 2.5 bads are exactly 10, so five bins meet the limit.
    x, y, w = _halved_bads(lambda i: 60 - 2 * i)
    cuts = _cuts((x, y), w=w, min_bin_n_event=10, min_n_bins=5)
    assert _weighted(x, y, w, cuts)[1].tolist() == [10.0] * 5


def test_fractional_weights_respect_an_event_maximum():
    # Neighbours 2k and 2k + 1 share a bad rate, so fewer bins want to join them, but that makes 5 bads.
    x, y, w = _halved_bads(lambda i: 60 - 2 * (i // 2))
    cuts = _cuts((x, y), w=w, max_bin_n_event=4, gamma=0, minimise_bins=True)
    assert _weighted(x, y, w, cuts)[1].tolist() == [2.5] * 20


@pytest.mark.parametrize("field, column", [("bin_size", 0), ("bin_n_event", 1), ("bin_n_nonevent", 2)])
@pytest.mark.parametrize("weight", [0.013, 0.37, 1.499])
def test_fractional_weights_keep_every_limit(data, field, column, weight):
    x, y = data
    w = np.where(np.arange(len(x)) % 3 == 0, weight, 2 * weight)
    total = _weighted(x, y, w, [])[column][0]
    lo, hi = math.ceil(total / 8), math.floor(total / 3)
    sizes = _weighted(x, y, w, _cuts(data, w=w, **{f"min_{field}": lo, f"max_{field}": hi}))[column]
    assert len(sizes) >= 3
    assert lo <= sizes.min() and sizes.max() <= hi


def test_weights_that_sum_to_the_limit_meet_it():
    # Ten weights of 0.1 add up to 0.9999999999999999.
    x = np.repeat(np.arange(20.0), 10)
    y = (np.tile(np.arange(10), 20) < np.repeat(np.arange(20) % 9 + 1, 10)).astype(float)
    assert len(_cuts((x, y), w=np.full(200, 0.1), min_bin_size=1, max_bin_size=1)) == 19


@pytest.mark.parametrize("total", [0.5, 1, 700.5])
def test_balance_penalty_does_not_depend_on_the_scale_of_the_weights(data, total):
    n = len(data[0])
    assert _cuts(data, w=np.full(n, total / n), gamma=0.5) == _cuts(data, gamma=0.5)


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
