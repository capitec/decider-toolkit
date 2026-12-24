"""`fit_bins` finds Credit Crate's quantile cuts, isolates special values and missing, and sets the WOE."""
import math
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from decikit.analytics.binning import (ManualBinning, OptimalBinning, QuantileBinning, apply_bins, bin_table,
                                      fit_bins)
from decikit.types.bins import Bins

DATA = pl.read_csv(Path(__file__).parents[1] / "resources" / "iv_table_test_data.csv")


def test_quantile_cuts_are_credit_crates_find_bin_buckets():
    # Credit Crate: find_bin_buckets(df["age"], df["default"], bin_count=4) == [29, 38, 48]
    bins = fit_bins(DATA["age"], DATA["default"], QuantileBinning(4))

    assert bins.labels == ("(-inf, 29]", "(29, 38]", "(38, 48]", "(48, inf]", "missing")
    assert bins.feature == "age"


def test_docstring_example_of_find_bin_buckets():
    # Credit Crate: find_bin_buckets(feature, target, "q_binning", 5) == [3, 5, 6, 8]
    bins = fit_bins(pl.Series("variable", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), method=QuantileBinning(5))

    assert [b.upper_bound for b in bins.bins[:4]] == [3, 5, 6, 8]


def test_the_woe_of_each_bin_is_the_bin_tables():
    bins = fit_bins(DATA["age"], DATA["default"], QuantileBinning(4))

    assert [b.woe for b in bins.bins] == bin_table(DATA["age"], DATA["default"], bins)["woe"].to_list()


def test_without_a_target_the_bins_have_no_woe():
    assert all(b.woe is None for b in fit_bins(DATA["age"]).bins)


def test_special_values_and_missing_do_not_move_the_cuts():
    plain = fit_bins(pl.Series("x", [1, 2, 3, 4]), method=QuantileBinning(2))
    noisy = fit_bins(pl.Series("x", [1, 2, 3, 4, -999, -999, -999, None]), method=QuantileBinning(2),
                     special_values=[-999])

    assert noisy.labels == (*plain.labels[:-1], "-999", "missing")


def test_manual_cuts_and_labels():
    bins = fit_bins(pl.Series("age", [22, 31, 45]), method=ManualBinning([25, 40], labels=["young", "mid", "old"]))

    assert bins.labels == ("young", "mid", "old", "missing")


def test_manual_groups_for_a_categorical_feature():
    bins = fit_bins(pl.Series("tier", ["gold", "silver", "bronze"]), method=ManualBinning(["gold", ["silver", "bronze"]]))

    assert bins.labels == ("gold", "silver, bronze", "missing")


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, pl.Enum(["1", "2", "3"])], ids=str)
@pytest.mark.parametrize("groups", [[[1], [2, 3]], [1.5, 2.5], ["1", ["2", 3]], [["1"], True]])
def test_manual_groups_that_are_not_text_are_refused_for_a_text_feature(dtype, groups):
    with pytest.raises(TypeError, match="'grade' is .*; ManualBinning needs groups of text levels for it, not"):
        fit_bins(pl.Series("grade", ["1", "2", "3", None], dtype=dtype), method=ManualBinning(groups))


@pytest.mark.parametrize("groups", [[[True], [False]], [True, False], [True, "false"], ["true", "false"]])
def test_manual_groups_of_true_and_false_match_a_boolean_feature(groups):
    flag, bad = pl.Series("flag", [True, True, True, False, False, None]), pl.Series("bad", [1, 1, 0, 0, 1, 0])

    bins = fit_bins(flag, bad, ManualBinning(groups))

    assert bins.labels == ("true", "false", "missing")
    assert bin_table(flag, bad, bins)["count"].to_list() == [3, 2, 1]
    expected = ["true", "true", "true", "false", "false", "missing"]
    assert apply_bins(flag, bins, to="bin").to_list() == expected
    assert [apply_bins(v, bins, to="bin") for v in flag] == expected


@pytest.mark.parametrize("groups", [[[1], [0]], [0.5], ["True", "False"], [True, "no"]])
def test_manual_groups_that_no_boolean_matches_are_refused(groups):
    with pytest.raises(TypeError, match="'flag' is Boolean; ManualBinning needs groups of True and False for it, not"):
        fit_bins(pl.Series("flag", [True, False, None]), method=ManualBinning(groups))


def test_manual_groups_may_name_a_level_the_sample_does_not_have():
    bins = fit_bins(pl.Series("tier", ["gold", "silver"]), method=ManualBinning(["gold", ["silver", "bronze"]]))

    assert apply_bins("bronze", bins, to="bin") == "silver, bronze"


def test_manual_binning_of_a_column_with_no_type_puts_every_row_in_the_missing_bin():
    nothing, bad = pl.Series("x", [None, None]), pl.Series("bad", [0, 1])

    assert bin_table(nothing, bad, fit_bins(nothing, bad, ManualBinning([1, 2])))["count"].to_list() == [0, 0, 2]


def test_quantile_binning_gives_a_categorical_feature_one_bin_per_level():
    bins = fit_bins(pl.Series("tier", ["b", "a", None, "b"]), pl.Series("t", [0, 1, 1, 0]))

    assert bins.labels == ("a", "b", "missing")
    assert isinstance(Bins.load(bins.to_json()), Bins)


@pytest.mark.parametrize("special_values", [None, ["missing"]])
def test_a_level_or_special_value_named_missing_keeps_the_null_bin_apart(special_values):
    feature = pl.Series("employment", ["salaried", "missing", "self-employed", None])

    bins = fit_bins(feature, pl.Series("bad", [0, 1, 1, 0]), special_values=special_values)

    assert bins.labels[-1] == "missing (null)"
    assert apply_bins(feature, bins, to="bin").to_list() == ["salaried", "missing", "self-employed", "missing (null)"]


def test_a_weighted_quantile_follows_the_weights():
    bins = fit_bins(pl.Series("x", [1, 2, 3, 4]), method=QuantileBinning(2), weight=pl.Series([10.0, 1.0, 1.0, 1.0]))

    assert bins.bins[0].upper_bound == 1


def test_weighted_quantile_cuts_do_not_depend_on_the_weight_scale():
    x = pl.Series("x", [float(i) for i in range(1, 101)])
    method = QuantileBinning(4)
    plain = fit_bins(x, method=method).labels
    uneven = pl.Series([1.0 + i % 3 for i in range(100)])

    for scale in (0.5, 0.01, 7.0):
        assert fit_bins(x, method=method, weight=pl.Series([scale] * 100)).labels == plain
        assert fit_bins(x, method=method, weight=uneven * scale).labels == fit_bins(x, method=method, weight=uneven).labels


def test_a_weight_near_zero_cuts_as_a_zero_weight_does():
    x = pl.Series("x", [float(i) for i in range(20)])
    method = QuantileBinning(10)
    zero = fit_bins(x, method=method, weight=pl.Series([0.0] + [1.0] * 19)).labels

    assert zero == fit_bins(x.slice(1), method=method).labels
    assert fit_bins(x, method=method, weight=pl.Series([1e-9] + [1.0] * 19)).labels == zero
    assert fit_bins(x, method=method, weight=pl.Series([1e-300] + [1e10] * 19)).labels == zero


@pytest.mark.parametrize("bad", [math.nan, -1.0, math.inf])
def test_a_nan_negative_or_infinite_weight_is_refused(bad):
    with pytest.raises(ValueError, match="weight must be finite and not negative"):
        fit_bins(pl.Series("x", [1.0, 2.0, 3.0]), method=QuantileBinning(2), weight=pl.Series([bad, 1.0, 1.0]))


@pytest.mark.parametrize("method", [QuantileBinning(2), ManualBinning([2.0]), OptimalBinning()])
@pytest.mark.parametrize("bad", [math.nan, None, -1.0, math.inf])
def test_every_method_refuses_a_missing_nan_negative_or_infinite_weight(method, bad):
    feature, target = pl.Series("x", [None, 1.0, 2.0, 3.0, 4.0]), pl.Series("bad", [0, 1, 0, 1, 0])

    with pytest.raises(ValueError, match="weight must be finite and not negative"):
        fit_bins(feature, target, method, weight=pl.Series([bad, 1.0, 1.0, 1.0, 1.0], dtype=pl.Float64))


def test_pandas_input():
    bins = fit_bins(DATA["age"].to_pandas(), DATA["default"].to_pandas(), QuantileBinning(4))

    assert bins.labels[:4] == ("(-inf, 29]", "(29, 38]", "(38, 48]", "(48, inf]")
    assert fit_bins(pd.Series([1.0, None, 3.0])).labels[-1] == "missing"


def test_optimal_binning_needs_a_target():
    with pytest.raises(ValueError, match="pass target="):
        fit_bins(DATA["age"], method=OptimalBinning())


def test_optimal_binning_leaves_rows_with_a_missing_target_out():
    pytest.importorskip("ortools")
    labelled_x = [i / 10 for i in range(1000)]
    labelled_y = [int(i % 10 < (3 if i < 500 else 1)) for i in range(1000)]
    x = pl.Series("x", labelled_x + [i / 40 for i in range(2000)])
    y = pl.Series("bad", labelled_y + [None] * 2000, dtype=pl.Int64)
    method = OptimalBinning(monotonic_trend="ascending", time_limit=10)

    labelled_only = fit_bins(pl.Series("x", labelled_x), pl.Series("bad", labelled_y), method)
    assert fit_bins(x, y, method).labels == labelled_only.labels

    levels = pl.Series("grade", ["a"] * 40 + ["b"] * 40 + ["c"] * 40 + ["a"] * 200)
    rated = pl.Series("bad", [int(i % 10 < 5) for i in range(40)] + [int(i % 10 < 2) for i in range(40)]
                      + [int(i % 10 < 1) for i in range(40)] + [None] * 200, dtype=pl.Int64)
    assert fit_bins(levels, rated, OptimalBinning(time_limit=10)).labels == fit_bins(
        levels.head(120), rated.head(120), OptimalBinning(time_limit=10)).labels


def test_optimal_binning_respects_its_constraints():
    pytest.importorskip("ortools")
    import numpy as np

    rng = np.random.default_rng(1)
    x = rng.normal(650, 90, 3000)
    bad = (rng.random(3000) < 1 / (1 + np.exp((x - 620) / 45))).astype(int)
    feature, target = pl.Series("score", x), pl.Series("bad", bad)

    bins = fit_bins(feature, target, OptimalBinning(monotonic_trend="descending", max_n_bins=4))
    rates = bin_table(feature, target, bins)["bad_rate"].drop_nulls().to_list()

    assert len(rates) <= 4
    assert rates == sorted(rates, reverse=True)
