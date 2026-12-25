"""`feature_scores`: IV, absolute Gini, PSI and missing share per feature."""
import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from decikit.analytics.binning import QuantileBinning, fit_bins
from decikit.analytics.metrics import gini, iv
from decikit.analytics.selection import feature_scores, select_by_iv, select_by_psi


def test_scores_one_row_per_feature_in_column_order_without_the_named_target(credit):
    scores = feature_scores(credit, "default")

    assert scores.columns == ["feature", "iv", "gini", "psi", "missing_share"]
    assert scores["feature"].to_list() == ["account_id", "credit_score", "utilisation", "noise"]
    assert scores["psi"].null_count() == 4


def test_gini_matches_credit_crate(credit):
    scores = feature_scores(credit, "default")

    # Credit Crate: abs(gini(default, feature)) on this data.
    got = dict(zip(scores["feature"], scores["gini"]))
    assert got["credit_score"] == pytest.approx(0.7000325398613303)
    assert got["utilisation"] == pytest.approx(0.48632074291006444)
    assert got["noise"] == pytest.approx(0.033015443918800846)


def test_iv_equals_iv_on_quantile_bins(credit):
    scores = feature_scores(credit, "default", n_bins=5)

    bins = fit_bins(credit["utilisation"], credit["default"], QuantileBinning(5))
    expected = iv(credit["utilisation"], credit["default"], bins)
    assert scores.filter(feature="utilisation")["iv"].item() == pytest.approx(expected)


def test_a_reversed_feature_has_the_same_gini_as_the_forward_one(credit):
    flipped = credit.with_columns(credit_score=-pl.col("credit_score"))

    assert feature_scores(flipped, "default").filter(feature="credit_score")["gini"].item() == pytest.approx(
        0.7000325398613303)


def test_selection_by_each_score_agrees_with_credit_crate(credit):
    scores = feature_scores(credit, "default")
    by = dict(zip(scores["feature"], zip(scores["iv"], scores["gini"])))

    # Credit Crate filter_iv(min_iv=0.1) keeps noise and filter_iv(min_iv=0.3) drops it;
    # filter_gini(min_gini=0.1) drops it.
    assert by["noise"][0] > 0.1 and by["noise"][0] < 0.3
    assert by["noise"][1] < 0.1
    assert min(by["credit_score"][0], by["utilisation"][0]) > 0.3


def test_a_series_target_needs_one_value_per_row(credit):
    with pytest.raises(ValueError, match="target has 3 values but the frame has 400 rows"):
        feature_scores(credit, pl.Series("default", [0, 1, 0]))


def test_a_named_target_must_be_a_column(credit):
    with pytest.raises(ValueError, match="target column 'nope' is not in the frame"):
        feature_scores(credit, "nope")


def test_a_series_target_named_like_a_column_is_not_scored(credit):
    scores = feature_scores(credit.select("credit_score", "default"), credit["default"])

    assert scores["feature"].to_list() == ["credit_score"]


def test_a_series_target_outside_the_frame_scores_every_column(credit):
    features = credit.drop("default")

    scores = feature_scores(features, credit["default"].alias("anything"))

    assert scores["feature"].to_list() == features.columns


def test_a_boolean_target_is_the_same_as_zero_one(credit):
    flag = credit["default"].cast(pl.Boolean)

    assert_frame_equal(feature_scores(credit.drop("default"), flag), feature_scores(credit.drop("default"), credit["default"]))


def test_categorical_features_are_scored_with_an_iv_and_no_gini():
    df = pl.DataFrame({
        "channel": ["web", "web", "branch", "branch", "app", "app", "web", "branch", "app", "web"] * 3,
        "flag": [True, False] * 15,
        "bad": [1, 1, 0, 0, 0, 1, 1, 0, 0, 1] * 3,
    })

    scores = feature_scores(df, "bad")

    assert scores["iv"].is_not_null().all()
    assert scores["gini"].is_null().all()
    assert scores.filter(feature="channel")["iv"].item() > 0.1


def test_a_decimal_feature_scores_as_its_float_values(credit, later_credit):
    weight = pl.Series("w", np.arange(len(credit)) % 3 + 1.0)
    money = pl.when(pl.col("noise") > 0.1).then(pl.col("credit_score").cast(pl.Decimal(12, 2)))
    data, current = (df.select("default", balance=money) for df in (credit, later_credit))
    floats, float_current = (df.with_columns(pl.col("balance").cast(pl.Float64)) for df in (data, current))

    scores = feature_scores(data, "default", current=current, weight=weight)

    assert scores["gini"].item() > 0.6
    assert_frame_equal(scores, feature_scores(floats, "default", current=float_current, weight=weight))


def test_a_date_feature_has_no_iv_or_gini():
    df = pl.DataFrame({"opened": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 10), eager=True),
                       "bad": [0, 1] * 5})

    row = feature_scores(df, "bad").row(0, named=True)

    assert (row["iv"], row["gini"], row["missing_share"]) == (None, None, 0.0)


def test_missing_share_counts_null_and_nan():
    df = pl.DataFrame({"x": [1.0, None, float("nan"), 4.0], "bad": [0, 1, 0, 1]})

    assert feature_scores(df, "bad")["missing_share"].to_list() == [0.5]


@pytest.mark.parametrize("missing", [
    pl.Series([None] * 6, dtype=pl.Float64), pl.Series([float("nan")] * 6), pl.Series([float("nan"), None] * 3),
    pl.Series([float("nan")] * 6, dtype=pl.Float32), pl.Series([None] * 6)],
    ids=["null", "nan", "mixed", "nan32", "untyped"])
def test_an_all_missing_feature_scores_null_except_for_its_missing_share(missing):
    df = pl.DataFrame({"x": missing, "bad": [0, 1, 0, 1, 0, 1]})

    assert feature_scores(df, "bad", current=df).row(0) == ("x", None, None, None, 1.0)


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_a_feature_with_values_only_in_rows_of_weight_zero_is_all_missing(missing):
    df = pl.DataFrame({"x": [missing, missing, 1.0, 2.0], "w": [1, 1, 0, 0], "bad": [0, 1, 0, 1]})

    assert feature_scores(df, "bad", weight="w").row(0) == ("x", None, None, None, 1.0)


def test_a_single_class_target_gives_no_scores_instead_of_failing():
    df = pl.DataFrame({"x": [1.0, 2, 3, 4], "bad": [0, 0, 0, 0]})

    row = feature_scores(df, "bad").row(0, named=True)

    assert row["iv"] is None and row["gini"] is None


def test_special_values_get_their_own_bin():
    x = [1.0, 2, 3, 4, 5, 6, -1, -1, -1, -1] * 3
    bad = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1] * 3
    df = pl.DataFrame({"x": x, "bad": bad})

    plain = feature_scores(df, "bad", n_bins=3).filter(feature="x")["iv"].item()
    special = feature_scores(df, "bad", n_bins=3, special_values=[-1]).filter(feature="x")["iv"].item()

    assert special != pytest.approx(plain)


@pytest.mark.parametrize("special_values", [[-999], [-999, "-999"]])
def test_a_special_value_that_another_column_holds_as_text_does_not_stop_the_scoring(special_values):
    df = pl.DataFrame({"score": [-999, 610, 640, 700, 720, -999, 655, 690] * 5,
                       "segment": ["-999", "A", "B", "A", "B", "A", "B", "-999"] * 5,
                       "bad": [1, 1, 0, 0, 0, 1, 0, 1] * 5})

    got = feature_scores(df, "bad", current=df[:21], special_values=special_values)

    alone = [feature_scores(df.select(name, "bad"), "bad", current=df[:21], special_values=codes)
             for name, codes in (("score", [-999]), ("segment", None))]
    assert_frame_equal(got, pl.concat(alone))
    assert select_by_iv(df, "bad", 0.01, special_values=special_values).columns == df.columns
    assert select_by_psi(df, df, special_values=special_values).columns == df.columns


def test_psi_is_filled_only_when_current_is_given_and_defaults_the_baseline_to_data(credit, later_credit):
    scores = feature_scores(credit, "default", current=later_credit)

    by = dict(zip(scores["feature"], scores["psi"]))
    assert by["credit_score"] == pytest.approx(0.020007, abs=1e-6)
    assert by["noise"] == pytest.approx(0.03745, abs=1e-5)
    assert by["utilisation"] > 1


def test_psi_of_a_population_against_itself_is_zero(credit):
    scores = feature_scores(credit, "default", current=credit)

    assert scores["psi"].to_list() == pytest.approx([0.0] * 4)


def test_psi_compares_current_with_an_explicit_baseline(credit, later_credit):
    scores = feature_scores(later_credit, "default", baseline=credit, current=later_credit)

    assert scores.filter(feature="utilisation")["psi"].item() > 1


def test_a_feature_missing_from_current_has_a_null_psi(credit, later_credit):
    scores = feature_scores(credit, "default", current=later_credit.drop("noise"))

    assert scores.filter(feature="noise")["psi"].item() is None
    assert scores.filter(feature="credit_score")["psi"].item() is not None


def test_psi_is_unweighted(credit, later_credit):
    weights = pl.Series("w", np.arange(len(credit)) % 3 + 1.0)

    weighted = feature_scores(credit, "default", current=later_credit, weight=weights)
    plain = feature_scores(credit, "default", current=later_credit)

    assert weighted["psi"].to_list() == plain["psi"].to_list()
    assert weighted["iv"].to_list() != plain["iv"].to_list()


def test_a_weight_of_one_equals_no_weight(credit, later_credit):
    got = feature_scores(credit.with_columns(w=pl.lit(1.0)), "default", current=later_credit, weight="w")

    assert_frame_equal(got, feature_scores(credit, "default", current=later_credit))


def test_the_iv_is_weighted_through_the_bins_and_the_counts(credit):
    weight = pl.Series("w", np.arange(len(credit)) % 3 + 1.0)
    feature, target = credit["utilisation"], credit["default"]

    got = feature_scores(credit, "default", weight=weight).filter(feature="utilisation")["iv"].item()

    bins = fit_bins(feature, target, QuantileBinning(10), None, weight)
    assert got == pytest.approx(iv(feature, target, bins, weight))


def test_a_weight_of_two_equals_the_row_twice():
    x = [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10, None, 12]
    bad = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0]
    weight = [1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1]
    weighted = pl.DataFrame({"x": x, "bad": bad, "w": weight})
    repeated = pl.DataFrame({"x": x, "bad": bad}).with_columns(w=pl.Series(weight)).select(
        pl.all().repeat_by("w").explode()).drop("w")

    got = feature_scores(weighted, "bad", n_bins=3, weight="w")
    expected = feature_scores(repeated, "bad", n_bins=3)

    assert got["gini"].item() == pytest.approx(expected["gini"].item())
    assert got["missing_share"].item() == pytest.approx(expected["missing_share"].item())
    assert got["iv"].item() == pytest.approx(expected["iv"].item())


def test_the_weight_column_is_never_scored(credit):
    weighted = credit.with_columns(w=pl.lit(2.0))

    assert "w" not in feature_scores(weighted, "default", weight="w")["feature"].to_list()


def test_a_weight_series_named_like_a_column_is_not_scored(credit):
    weighted = credit.with_columns(w=pl.lit(2.0))

    assert "w" not in feature_scores(weighted, "default", weight=weighted["w"])["feature"].to_list()


def test_a_weight_needs_one_value_per_row(credit):
    with pytest.raises(ValueError, match="weight has 2 values"):
        feature_scores(credit, "default", weight=pl.Series("w", [1.0, 2.0]))


def test_lazy_polars_and_pandas_agree_and_return_their_own_framework(credit, later_credit):
    expected = feature_scores(credit, "default", current=later_credit)

    lazy = feature_scores(credit.lazy(), "default", current=later_credit.lazy())
    pandas = feature_scores(credit.to_pandas(), "default", current=later_credit.to_pandas())
    mixed = feature_scores(credit.to_pandas(), credit["default"].to_pandas(), current=later_credit)

    assert isinstance(lazy, pl.DataFrame)
    assert_frame_equal(lazy, expected)
    assert isinstance(pandas, pd.DataFrame)
    assert_frame_equal(pl.from_pandas(pandas), expected)
    assert_frame_equal(pl.from_pandas(mixed), expected)


def test_inputs_are_not_mutated(credit, later_credit):
    before, later_before = credit.clone(), later_credit.clone()
    pandas = credit.to_pandas()
    pandas_before = pandas.copy()

    feature_scores(credit, "default", current=later_credit, weight=pl.Series("w", np.ones(len(credit))))
    feature_scores(pandas, "default")

    assert_frame_equal(credit, before)
    assert_frame_equal(later_credit, later_before)
    pd.testing.assert_frame_equal(pandas, pandas_before)
