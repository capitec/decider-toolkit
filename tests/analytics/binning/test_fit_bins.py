"""`fit_bins` finds Credit Crate's quantile cuts, isolates special values and missing, and sets the WOE."""
import math
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from decikit.analytics.binning import ManualBinning, OptimalBinning, QuantileBinning, apply_bins, fit_bins
from decikit.analytics.metrics import iv_table
from decikit.types.bins import Bins, FeatureBins

DATA = pl.read_csv(Path(__file__).parents[1] / "resources" / "iv_table_test_data.csv")


def test_quantile_cuts_are_credit_crates_find_bin_buckets():
    # Credit Crate: find_bin_buckets(df["age"], df["default"], bin_count=4) == [29, 38, 48]
    bins = fit_bins(DATA["age"], DATA["default"], QuantileBinning(4))["age"]

    assert bins.labels == ("(-inf, 29]", "(29, 38]", "(38, 48]", "(48, inf]", "missing")
    assert bins.feature == "age"


def test_docstring_example_of_find_bin_buckets():
    # Credit Crate: find_bin_buckets(feature, target, "q_binning", 5) == [3, 5, 6, 8]
    bins = fit_bins(pl.Series("variable", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), method=QuantileBinning(5))["variable"]

    assert [b.upper_bound for b in bins.bins[:4]] == [3, 5, 6, 8]


def test_the_woe_of_each_bin_is_the_iv_tables():
    bins = fit_bins(DATA["age"], DATA["default"], QuantileBinning(4))["age"]

    assert [b.woe for b in bins.bins] == iv_table(DATA["age"], DATA["default"], bins)["woe"].to_list()


def test_without_a_target_the_bins_have_no_woe():
    assert all(b.woe is None for b in fit_bins(DATA["age"])["age"].bins)


def test_special_values_and_missing_do_not_move_the_cuts():
    plain = fit_bins(pl.Series("x", [1, 2, 3, 4]), method=QuantileBinning(2))["x"]
    noisy = fit_bins(pl.Series("x", [1, 2, 3, 4, -999, -999, -999, None]), method=QuantileBinning(2),
                     special_values=[-999])["x"]

    assert noisy.labels == (*plain.labels[:-1], "-999", "missing")


def test_manual_cuts_and_labels():
    bins = fit_bins(pl.Series("age", [22, 31, 45]), method=ManualBinning([25, 40], labels=["young", "mid", "old"]))["age"]

    assert bins.labels == ("young", "mid", "old", "missing")


def test_manual_groups_for_a_categorical_feature():
    bins = fit_bins(pl.Series("tier", ["gold", "silver", "bronze"]), method=ManualBinning(["gold", ["silver", "bronze"]]))["tier"]

    assert bins.labels == ("gold", "silver, bronze", "missing")


def test_quantile_binning_gives_a_categorical_feature_one_bin_per_level():
    bins = fit_bins(pl.Series("tier", ["b", "a", None, "b"]), pl.Series("t", [0, 1, 1, 0]))["tier"]

    assert bins.labels == ("a", "b", "missing")
    assert isinstance(FeatureBins.load(bins.to_json()), FeatureBins)


@pytest.mark.parametrize("special_values", [None, ["missing"]])
def test_a_level_or_special_value_named_missing_keeps_the_null_bin_apart(special_values):
    feature = pl.Series("employment", ["salaried", "missing", "self-employed", None])

    bins = fit_bins(feature, pl.Series("bad", [0, 1, 1, 0]), special_values=special_values)

    assert bins["employment"].labels[-1] == "missing (null)"
    assert apply_bins(feature, bins, to="bin").to_list() == ["salaried", "missing", "self-employed", "missing (null)"]


def test_a_weighted_quantile_follows_the_weights():
    bins = fit_bins(pl.Series("x", [1, 2, 3, 4]), method=QuantileBinning(2), weight=pl.Series([10.0, 1.0, 1.0, 1.0]))["x"]

    assert bins.bins[0].upper_bound == 1


def _labels(feature, **kwargs):
    return fit_bins(feature, **kwargs)[feature.name].labels


def test_weighted_quantile_cuts_do_not_depend_on_the_weight_scale():
    x = pl.Series("x", [float(i) for i in range(1, 101)])
    method = QuantileBinning(4)
    plain = _labels(x, method=method)
    uneven = pl.Series([1.0 + i % 3 for i in range(100)])

    for scale in (0.5, 0.01, 7.0):
        assert _labels(x, method=method, weight=pl.Series([scale] * 100)) == plain
        assert _labels(x, method=method, weight=uneven * scale) == _labels(x, method=method, weight=uneven)


def test_a_weight_near_zero_cuts_as_a_zero_weight_does():
    x = pl.Series("x", [float(i) for i in range(20)])
    method = QuantileBinning(10)
    zero = _labels(x, method=method, weight=pl.Series([0.0] + [1.0] * 19))

    assert zero == _labels(x.slice(1), method=method)
    assert _labels(x, method=method, weight=pl.Series([1e-9] + [1.0] * 19)) == zero
    assert _labels(x, method=method, weight=pl.Series([1e-300] + [1e10] * 19)) == zero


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


def test_a_frame_with_a_bad_weight_column_is_refused():
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "w": [1.0, -1.0, 1.0]})

    with pytest.raises(ValueError, match="weight must be finite and not negative"):
        fit_bins(frame, method=QuantileBinning(2), weight="w")


def test_pandas_input():
    bins = fit_bins(DATA["age"].to_pandas(), DATA["default"].to_pandas(), QuantileBinning(4))["age"]

    assert bins.labels[:4] == ("(-inf, 29]", "(29, 38]", "(38, 48]", "(48, inf]")
    assert fit_bins(pd.Series([1.0, None, 3.0]))["feature"].labels[-1] == "missing"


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

    labelled_only = fit_bins(pl.Series("x", labelled_x), pl.Series("bad", labelled_y), method)["x"]
    assert fit_bins(x, y, method)["x"].labels == labelled_only.labels

    levels = pl.Series("grade", ["a"] * 40 + ["b"] * 40 + ["c"] * 40 + ["a"] * 200)
    rated = pl.Series("bad", [int(i % 10 < 5) for i in range(40)] + [int(i % 10 < 2) for i in range(40)]
                      + [int(i % 10 < 1) for i in range(40)] + [None] * 200, dtype=pl.Int64)
    assert fit_bins(levels, rated, OptimalBinning(time_limit=10))["grade"].labels == fit_bins(
        levels.head(120), rated.head(120), OptimalBinning(time_limit=10))["grade"].labels


def test_optimal_binning_respects_its_constraints():
    pytest.importorskip("ortools")
    import numpy as np

    rng = np.random.default_rng(1)
    x = rng.normal(650, 90, 3000)
    bad = (rng.random(3000) < 1 / (1 + np.exp((x - 620) / 45))).astype(int)
    feature, target = pl.Series("score", x), pl.Series("bad", bad)

    bins = fit_bins(feature, target, OptimalBinning(monotonic_trend="descending", max_n_bins=4))["score"]
    rates = iv_table(feature, target, bins)["bad_rate"].drop_nulls().to_list()

    assert len(rates) <= 4
    assert rates == sorted(rates, reverse=True)


def test_a_frame_gives_a_binning_of_every_column_but_the_target_and_weight():
    data = DATA.with_columns(w=pl.lit(1.0))

    collection = fit_bins(data, target="default", method=QuantileBinning(4), special_values=[-999], weight="w")

    assert isinstance(collection, Bins)
    assert list(collection) == [c for c in DATA.columns if c != "default"]
    for name in collection:
        assert collection[name] == fit_bins(data[name], data["default"], QuantileBinning(4), special_values=[-999],
                                         weight=data["w"])[name]


def test_lazy_and_pandas_frames_give_the_same_binning():
    collection = fit_bins(DATA, target="default", method=QuantileBinning(4))

    assert fit_bins(DATA.lazy(), target="default", method=QuantileBinning(4)) == collection
    assert fit_bins(DATA.to_pandas(), target="default", method=QuantileBinning(4)) == collection


def test_a_frame_without_a_target_gives_bins_without_woe():
    collection = fit_bins(DATA.drop("default"), method=QuantileBinning(4))

    assert all(b.woe is None for bins in collection.values() for b in bins.bins)


def test_an_error_in_one_column_names_the_column():
    with pytest.raises(ValueError, match="pass target=") as error:
        fit_bins(DATA.select("age"), method=OptimalBinning())

    assert "while fitting the bins of 'age'" in error.value.__notes__


def test_a_frame_needs_a_feature_column():
    with pytest.raises(ValueError, match="no feature columns"):
        fit_bins(DATA.select("default"), target="default")


def test_a_series_gives_a_bins_of_that_one_feature():
    bins = fit_bins(DATA["age"], DATA["default"], QuantileBinning(4))

    assert isinstance(bins, Bins) and list(bins) == ["age"]
    assert list(fit_bins(pl.Series([1.0, 2.0, 3.0]))) == ["feature"]


def test_parallel_false_fits_the_columns_one_by_one_with_the_same_result():
    threaded = fit_bins(DATA, target="default", method=QuantileBinning(4))

    assert fit_bins(DATA, target="default", method=QuantileBinning(4), parallel=False) == threaded
    assert fit_bins(DATA.to_pandas(), target="default", method=QuantileBinning(4), parallel=False) == threaded
    assert fit_bins(DATA["age"], DATA["default"], QuantileBinning(4), parallel=False)["age"] == threaded["age"]
