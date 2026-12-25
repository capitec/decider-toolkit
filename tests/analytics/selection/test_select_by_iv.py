"""`select_by_iv` and `select_by_gini`: thin filters over `feature_scores`."""
import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from decikit.analytics.selection import feature_scores, select_by_gini, select_by_iv


def test_iv_filter_agrees_with_credit_crate(credit):
    # Credit Crate filter_iv(keep=["account_id"]) on this data.
    assert select_by_iv(credit, "default", min_iv=0.1, keep=["account_id"]).columns == [
        "account_id", "credit_score", "utilisation", "noise", "default"]
    assert select_by_iv(credit, "default", min_iv=0.3, keep=["account_id"]).columns == [
        "account_id", "credit_score", "utilisation", "default"]


def test_gini_filter_agrees_with_credit_crate(credit):
    assert select_by_gini(credit, "default", min_gini=0.02, keep=["account_id"]).columns == [
        "account_id", "credit_score", "utilisation", "noise", "default"]
    assert select_by_gini(credit, "default", min_gini=0.1, keep=["account_id"]).columns == [
        "account_id", "credit_score", "utilisation", "default"]


def test_the_target_is_not_scored_but_stays_in_the_result(credit):
    result = select_by_iv(credit, "default", min_iv=0.3)

    assert "default" in result.columns
    assert "default" not in feature_scores(credit, "default")["feature"].to_list()


def test_a_series_target_outside_the_frame_is_not_added_to_the_result(credit):
    result = select_by_gini(credit.drop("default"), credit["default"], min_gini=0.3)

    assert result.columns == ["credit_score", "utilisation"]


def test_keep_columns_are_never_dropped_or_scored(credit):
    result = select_by_iv(credit, "default", min_iv=0.3, keep=["noise"])

    assert result.columns == ["credit_score", "utilisation", "noise", "default"]


def test_column_order_is_the_input_order(credit):
    shuffled = credit.select("noise", "default", "utilisation", "credit_score")

    assert select_by_iv(shuffled, "default", min_iv=0.3).columns == ["default", "utilisation", "credit_score"]


def test_bounds_are_inclusive(credit):
    scores = feature_scores(credit, "default")
    exact_iv = scores.filter(feature="noise")["iv"].item()
    exact_gini = scores.filter(feature="noise")["gini"].item()

    assert "noise" in select_by_iv(credit, "default", min_iv=exact_iv, max_iv=exact_iv, keep=[]).columns
    assert "noise" in select_by_gini(credit, "default", min_gini=exact_gini, max_gini=exact_gini).columns
    assert "noise" not in select_by_iv(credit, "default", min_iv=exact_iv + 1e-9).columns


def test_max_iv_drops_suspiciously_strong_features(credit):
    result = select_by_iv(credit, "default", min_iv=0.0, max_iv=1.8)

    assert result.columns == ["account_id", "utilisation", "noise", "default"]


def test_a_feature_with_no_score_is_dropped_unless_kept():
    df = pl.DataFrame({"x": [1.0, 2, 3, 4, 5, 6], "empty": pl.Series([None] * 6, dtype=pl.Float64),
                       "bad": [0, 0, 1, 0, 1, 1]})

    assert select_by_iv(df, "bad", min_iv=0.0).columns == ["x", "bad"]
    assert select_by_gini(df, "bad", min_gini=0.0).columns == ["x", "bad"]
    assert select_by_iv(df, "bad", min_iv=0.0, keep=["empty"]).columns == ["x", "empty", "bad"]


def test_nan_and_untyped_all_missing_features_are_dropped():
    df = pl.DataFrame({"x": [1.0, 2, 3, 4, 5, 6], "nan": [float("nan")] * 6, "untyped": [None] * 6,
                       "bad": [0, 0, 1, 0, 1, 1]})

    assert select_by_iv(df, "bad", min_iv=0.0).columns == ["x", "bad"]
    assert select_by_iv(df, "bad", min_iv=0.0, keep=["untyped"]).columns == ["x", "untyped", "bad"]
    # Gini only judges numeric columns; one without a type passes through like a string column.
    assert select_by_gini(df, "bad", min_gini=0.0).columns == ["x", "untyped", "bad"]


def test_an_infinite_score_is_dropped():
    df = pl.DataFrame({"x": [1.0, 2, 3, 4], "bad": [0, 0, 0, 0]})

    assert select_by_iv(df, "bad", min_iv=0.0).columns == ["bad"]


def test_columns_the_metric_cannot_score_pass_through():
    df = pl.DataFrame({
        "opened": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 30), eager=True),
        "channel": ["web", "web", "branch", "branch", "app", "app"] * 5,
        "x": [float(i % 6) for i in range(30)],
        "bad": [1, 0, 1, 0, 0, 1] * 5,
    })

    # A date cannot be binned and a string has no Gini: both are kept unscored, as in Credit Crate.
    assert "opened" in select_by_iv(df, "bad", min_iv=100.0).columns
    assert "opened" in select_by_gini(df, "bad", min_gini=100.0).columns
    assert "channel" in select_by_gini(df, "bad", min_gini=100.0).columns
    assert select_by_iv(df, "bad", min_iv=100.0).columns == ["opened", "bad"]
    assert select_by_gini(df, "bad", min_gini=100.0).columns == ["opened", "channel", "bad"]


def test_categorical_features_are_scored_by_iv_and_pass_through_gini():
    df = pl.DataFrame({
        "channel": ["web", "web", "branch", "branch", "app", "app", "web", "branch", "app", "web"] * 3,
        "x": list(range(30)),
        "bad": [1, 1, 0, 0, 0, 1, 1, 0, 0, 1] * 3,
    })

    assert select_by_iv(df, "bad", min_iv=0.1).columns == ["channel", "x", "bad"]
    assert select_by_gini(df, "bad", min_gini=0.0).columns == ["channel", "x", "bad"]
    assert select_by_iv(df, "bad", min_iv=100.0).columns == ["bad"]


def test_a_decimal_feature_is_selected_by_its_score(credit):
    money = credit.with_columns(pl.col("credit_score", "noise").cast(pl.Decimal(12, 2)))

    expected = select_by_gini(credit, "default", min_gini=0.3).columns
    assert expected == ["credit_score", "utilisation", "default"]
    assert_frame_equal(select_by_gini(money, "default", min_gini=0.3), money.select(expected))


def test_a_weight_column_is_not_scored_and_stays(credit):
    weighted = credit.with_columns(w=pl.lit(2.0))

    assert select_by_iv(weighted, "default", min_iv=0.3, weight="w").columns == [
        "credit_score", "utilisation", "default", "w"]
    assert "w" in select_by_gini(weighted, "default", min_gini=0.3, weight="w").columns


def test_weights_change_the_scores_used(credit):
    weight = pl.Series("w", np.where(credit["default"].to_numpy() == 1, 10.0, 1.0))
    exact = feature_scores(credit, "default", weight=weight).filter(feature="noise")["gini"].item()

    assert "noise" in select_by_gini(credit, "default", min_gini=exact, weight=weight).columns
    assert "noise" not in select_by_gini(credit, "default", min_gini=exact + 1e-9, weight=weight).columns


def test_special_values_reach_the_bins():
    x = [1.0, 2, 3, 4, 5, 6, -1, -1, -1, -1] * 3
    bad = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1] * 3
    df = pl.DataFrame({"x": x, "bad": bad})
    plain = feature_scores(df, "bad", n_bins=3)["iv"].item()

    assert select_by_iv(df, "bad", min_iv=plain, n_bins=3).columns == ["x", "bad"]
    assert feature_scores(df, "bad", n_bins=3, special_values=[-1])["iv"].item() != pytest.approx(plain)


@pytest.mark.parametrize("select, kwargs", [(select_by_iv, {"min_iv": 0.3}), (select_by_gini, {"min_gini": 0.3})])
def test_lazy_in_lazy_out_and_pandas_keeps_dtypes_and_index(credit, select, kwargs):
    expected = select(credit, "default", **kwargs)

    lazy = select(credit.lazy(), "default", **kwargs)
    assert isinstance(lazy, pl.LazyFrame)
    assert_frame_equal(lazy.collect(), expected)

    pandas = credit.to_pandas().assign(city=pd.Categorical(["a", "b"] * 200))
    pandas.index = pd.RangeIndex(1000, 1400)
    result = select(pandas, "default", keep=["city"], **kwargs)
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == [*expected.columns, "city"]
    assert result.index.equals(pandas.index)
    assert result.dtypes.to_dict() == pandas[list(result.columns)].dtypes.to_dict()


@pytest.mark.parametrize("select, kwargs", [(select_by_iv, {"min_iv": 0.3}), (select_by_gini, {"min_gini": 0.3})])
def test_inputs_are_not_mutated(credit, select, kwargs):
    before = credit.clone()
    pandas = credit.to_pandas()
    pandas_before = pandas.copy()

    select(credit, "default", **kwargs)
    select(pandas, "default", **kwargs)

    assert_frame_equal(credit, before)
    pd.testing.assert_frame_equal(pandas, pandas_before)
