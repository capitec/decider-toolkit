"""`select_by_psi`: drops the features whose distribution shifted."""
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from decikit.analytics.metrics import psi
from decikit.analytics.binning import QuantileBinning, fit_bins
from decikit.analytics.selection import feature_scores, select_by_psi


def test_agrees_with_credit_crate(credit, later_credit):
    # Credit Crate filter_psi(keep=["account_id"]): only the shifted `utilisation` goes, at every threshold.
    for max_psi in (0.05, 0.25, 1.0):
        assert select_by_psi(credit, later_credit, max_psi=max_psi, keep=["account_id"]).columns == [
            "account_id", "credit_score", "noise", "default"]


def test_a_loose_threshold_keeps_everything_stable(credit, later_credit):
    assert select_by_psi(credit, later_credit, max_psi=100.0, keep=["account_id"]).columns == credit.columns


def test_keep_columns_are_never_dropped_even_when_shifted(credit, later_credit):
    assert "utilisation" in select_by_psi(credit, later_credit, keep=["utilisation"]).columns


def test_the_baseline_values_are_returned_unchanged(credit, later_credit):
    result = select_by_psi(credit, later_credit, keep=["account_id"])

    assert_frame_equal(result, credit.select(result.columns))


def test_the_bound_is_inclusive(credit, later_credit):
    exact = feature_scores(credit, "default", current=later_credit).filter(feature="noise")["psi"].item()

    assert "noise" in select_by_psi(credit, later_credit, max_psi=exact).columns
    assert "noise" not in select_by_psi(credit, later_credit, max_psi=exact - 1e-9).columns


def test_a_column_missing_from_current_is_dropped_unless_kept(credit, later_credit):
    current = later_credit.drop("noise")

    assert "noise" not in select_by_psi(credit, current, max_psi=100.0).columns
    assert "noise" in select_by_psi(credit, current, max_psi=100.0, keep=["noise"]).columns


def test_a_feature_with_no_psi_is_dropped():
    baseline = pl.DataFrame({"x": [1.0, 2, 3, 4], "empty": pl.Series([None] * 4, dtype=pl.Float64)})

    assert select_by_psi(baseline, baseline, max_psi=100.0).columns == ["x"]


@pytest.mark.parametrize("missing", [pl.Series([float("nan")] * 4), pl.Series([None] * 4)], ids=["nan", "untyped"])
def test_a_feature_all_missing_in_the_baseline_is_dropped(missing):
    baseline = pl.DataFrame({"x": [1.0, 2, 3, 4], "empty": missing})
    filled = baseline.with_columns(empty=pl.col("x"))

    assert select_by_psi(baseline, baseline, max_psi=100.0).columns == ["x"]
    assert select_by_psi(baseline, filled, max_psi=100.0).columns == ["x"]


def test_a_feature_with_baseline_values_only_in_rows_of_weight_zero_is_dropped():
    baseline = pl.DataFrame({"x": [1.0, 2, 3, 4], "empty": [None, None, 3.0, 4.0], "w": [1, 1, 0, 0]})

    assert select_by_psi(baseline, baseline, max_psi=100.0, baseline_weight="w",
                         current_weight="w").columns == ["x", "w"]


def test_missing_values_are_a_bin_of_their_own():
    baseline = pl.DataFrame({"x": [float(i) for i in range(1, 11)] * 10})
    current = baseline.with_columns(x=pl.when(pl.int_range(pl.len()) % 2 == 0).then(None).otherwise(pl.col("x")))

    assert select_by_psi(baseline, current, max_psi=0.25).columns == []
    assert select_by_psi(baseline, current, max_psi=100.0).columns == ["x"]


def test_a_column_psi_cannot_score_passes_through():
    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 5), eager=True)
    baseline = pl.DataFrame({"opened": dates, "x": [1.0, 2, 3, 4, 5]})
    current = pl.DataFrame({"opened": dates, "x": [100.0] * 5})

    assert select_by_psi(baseline, current, max_psi=0.1).columns == ["opened"]


def test_categorical_features_are_scored():
    baseline = pl.DataFrame({"channel": ["web"] * 50 + ["app"] * 50})
    stable, shifted = baseline, pl.DataFrame({"channel": ["web"] * 95 + ["app"] * 5})

    assert select_by_psi(baseline, stable).columns == ["channel"]
    assert select_by_psi(baseline, shifted).columns == []


def test_a_weight_of_one_equals_no_weight(credit, later_credit):
    weighted = credit.with_columns(bw=pl.lit(1.0))
    current = later_credit.with_columns(cw=pl.lit(1.0))

    result = select_by_psi(weighted, current, max_psi=0.03, baseline_weight="bw", current_weight="cw")

    assert result.columns == [*select_by_psi(credit, later_credit, max_psi=0.03).columns, "bw"]


def test_a_weight_of_two_equals_the_row_twice():
    x = [float(i) for i in range(1, 21)]
    weight = [2 if i % 4 == 0 else 1 for i in range(20)]
    baseline = pl.DataFrame({"x": x, "w": weight})
    duplicated = pl.DataFrame({"x": x}).with_columns(w=pl.Series(weight)).select(
        pl.col("x").repeat_by("w").explode())
    current = pl.DataFrame({"x": [float(i) for i in range(5, 25)]})
    exact = feature_scores(duplicated, duplicated["x"].alias("t"), current=current, n_bins=4)["psi"].item()

    assert select_by_psi(baseline, current, max_psi=exact, n_bins=4, baseline_weight="w").columns == ["x", "w"]
    assert select_by_psi(baseline, current, max_psi=exact - 1e-9, n_bins=4, baseline_weight="w").columns == ["w"]


def test_a_current_weight_of_two_equals_the_row_twice():
    baseline = pl.DataFrame({"x": [float(i) for i in range(1, 21)]})
    x = [float(i) for i in range(5, 25)]
    weight = [2 if i % 3 == 0 else 1 for i in range(20)]
    current = pl.DataFrame({"x": x, "cw": weight})
    duplicated = pl.DataFrame({"x": x}).with_columns(cw=pl.Series(weight)).select(
        pl.col("x").repeat_by("cw").explode())
    exact = feature_scores(baseline, baseline["x"].alias("t"), current=duplicated, n_bins=4)["psi"].item()

    assert select_by_psi(baseline, current, max_psi=exact, n_bins=4, current_weight="cw").columns == ["x"]
    assert select_by_psi(baseline, current, max_psi=exact - 1e-9, n_bins=4, current_weight="cw").columns == []


def test_the_weight_columns_are_not_scored_and_the_baseline_one_stays(credit, later_credit):
    baseline = credit.with_columns(w=pl.lit(2.0))
    current = later_credit.with_columns(cw=pl.lit(3.0))

    result = select_by_psi(baseline, current, max_psi=100.0, baseline_weight="w", current_weight="cw")

    assert result.columns == [*credit.columns, "w"]


def test_a_missing_weight_column_raises(credit, later_credit):
    with pytest.raises(ValueError, match="weight column 'nope' is not in the frame"):
        select_by_psi(credit, later_credit, baseline_weight="nope")


def test_lazy_in_lazy_out_and_pandas_keeps_dtypes_and_index(credit, later_credit):
    expected = select_by_psi(credit, later_credit, keep=["account_id"])

    lazy = select_by_psi(credit.lazy(), later_credit.lazy(), keep=["account_id"])
    assert isinstance(lazy, pl.LazyFrame)
    assert_frame_equal(lazy.collect(), expected)

    pandas = credit.to_pandas().assign(city=pd.Categorical(["a", "b"] * 200))
    pandas.index = pd.RangeIndex(1000, 1400)
    result = select_by_psi(pandas, later_credit.to_pandas(), keep=["account_id", "city"])
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == [*expected.columns, "city"]
    assert result.index.equals(pandas.index)
    assert result.dtypes.to_dict() == pandas[list(result.columns)].dtypes.to_dict()


def test_inputs_are_not_mutated(credit, later_credit):
    before, later_before = credit.clone(), later_credit.clone()
    pandas, later_pandas = credit.to_pandas(), later_credit.to_pandas()
    pandas_before = pandas.copy()

    select_by_psi(credit, later_credit)
    select_by_psi(pandas, later_pandas)

    assert_frame_equal(credit, before)
    assert_frame_equal(later_credit, later_before)
    pd.testing.assert_frame_equal(pandas, pandas_before)
