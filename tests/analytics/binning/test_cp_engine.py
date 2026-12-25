from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("ortools")

from decikit.analytics.binning._methods._cp import _CPBinning  # noqa: E402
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


SEPARATED = np.arange(1000.0), np.repeat([0.0, 1.0], 500)


@pytest.mark.parametrize("w", [None, np.full(1000, 0.5)])
def test_a_perfect_separator_is_cut_between_the_classes(w):
    assert _cuts(SEPARATED, w=w) == [499.5]


def test_ranges_of_one_class_can_be_split_to_meet_the_limits():
    n, _, _ = _stats(SEPARATED, _cuts(SEPARATED, min_n_bins=5))
    assert len(n) == 5
    n, _, _ = _stats(SEPARATED, _cuts(SEPARATED, max_bin_size=300))
    assert n.max() <= 300


def test_a_range_of_one_class_keeps_its_cuts_beside_a_mixed_one():
    x = np.arange(1000.0)
    y = np.where(x < 300, 0, x % 2)
    n, e, _ = _stats((x, y), _cuts((x, y)))
    assert (n[0], e[0]) == (300, 0)


def test_limits_of_one_good_and_one_bad_rule_out_bins_of_one_class(data):
    x, y = data
    y = np.where(x < np.quantile(x, 0.2), 1.0, y)
    n, e, _ = _stats((x, y), _cuts((x, y), min_bin_n_event=1, min_bin_n_nonevent=1))
    assert len(n) > 1
    assert e.min() >= 1 and (n - e).min() >= 1


def test_pre_bins_without_weight_are_skipped(data):
    x, y = data
    w = np.where((x > -1) & (x < 0) | (x > 1), 0.0, 1.0)
    cuts = _cuts((x, y), w=w)
    n = np.bincount(np.digitize(x, cuts, right=True), weights=w)
    assert len(n) > 1 and n.min() > 0
    assert _cuts((x, y), w=y) == []  # only the bads weigh anything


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
