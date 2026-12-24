"""`gini` and `roc_auc` give the Rust plugin's numbers as a LazyFrame query, drop missing values and take weights."""
import math

import polars as pl
import pytest

from decikit.analytics.metrics import gini, roc_auc

TARGET = pl.Series("target", [0, 0, 1, 1, 1])
PREDICTION = pl.Series("prediction", [0.1, 0.4, 0.35, 0.8, 0.7])


def test_the_numbers_are_the_rust_plugins(scored):
    # Credit Crate (Rust pl_roc_auc): gini 0.7402247536945807, roc_auc 0.8701123768472904
    assert gini(scored["bad"], scored["pd"]) == pytest.approx(0.7402247536945807, abs=1e-12)
    assert roc_auc(scored["bad"], scored["pd"]) == pytest.approx(0.8701123768472904, abs=1e-12)


def test_docstring_examples():
    assert roc_auc(TARGET, PREDICTION) == pytest.approx(5 / 6)
    assert gini(TARGET, PREDICTION) == pytest.approx(2 / 3)


def test_ties_get_half_credit():
    assert roc_auc(pl.Series([0, 1]), pl.Series([0.5, 0.5])) == pytest.approx(0.5)


def test_a_reversed_ranking_is_negative():
    assert gini(TARGET, -PREDICTION) == pytest.approx(-2 / 3)


def test_missing_values_are_dropped():
    target = pl.Series([0, 0, 1, 1, 1, None, 0])
    prediction = pl.Series([0.1, 0.4, 0.35, 0.8, 0.7, 0.9, None])

    assert gini(target, prediction) == pytest.approx(gini(TARGET, PREDICTION))
    assert gini(TARGET, PREDICTION.set(pl.Series([False, True, False, False, False]), math.nan)) == pytest.approx(
        gini(pl.Series([0, 1, 1, 1]), pl.Series([0.1, 0.35, 0.8, 0.7])))


def test_a_nan_target_or_weight_is_dropped_like_a_null():
    target = pl.Series([0.0, 0.0, 1.0, 1.0, 1.0, math.nan])
    prediction = pl.concat([PREDICTION, pl.Series([0.05])])
    weight = pl.Series([1.0] * 5 + [math.nan])

    assert gini(target, prediction) == pytest.approx(gini(TARGET, PREDICTION))
    assert gini(target.fill_nan(1.0), prediction, weight) == pytest.approx(gini(TARGET, PREDICTION))


@pytest.mark.parametrize("other", [2, 9, -1, 0.5, math.inf])
def test_a_target_other_than_0_or_1_is_left_out(other):
    # An indeterminate coded 2 is neither a bad nor a good, so it is in no pair, as in bin_table.
    target = pl.Series([0, 0, other, 1, 1, 1, other], dtype=pl.Float64, strict=False)
    prediction = pl.Series([0.1, 0.4, 0.2, 0.35, 0.8, 0.7, 0.9])
    weight = pl.Series([2.0, 1.0, 3.0, 1.0, 1.0, 1.0, 5.0])
    weighted = gini(TARGET, PREDICTION, pl.Series([2.0, 1.0, 1.0, 1.0, 1.0]))

    assert roc_auc(target, prediction) == pytest.approx(roc_auc(TARGET, PREDICTION))
    assert gini(target, prediction) == pytest.approx(gini(TARGET, PREDICTION))
    assert gini(target, prediction, weight) == pytest.approx(weighted)
    assert gini(target.to_pandas(), prediction.to_pandas()) == pytest.approx(gini(TARGET, PREDICTION))


def test_one_class_only_is_nan():
    assert math.isnan(gini(pl.Series([1, 1]), pl.Series([0.1, 0.2])))
    assert math.isnan(roc_auc(pl.Series([0, 0]), pl.Series([0.1, 0.2])))
    assert math.isnan(roc_auc(pl.Series([-1, 1, 1]), pl.Series([0.1, 0.2, 0.3])))


def test_a_weight_of_two_counts_a_row_twice():
    weighted = gini(TARGET, PREDICTION, pl.Series([2.0, 1.0, 1.0, 1.0, 1.0]))

    assert weighted == pytest.approx(gini(pl.Series([0, 0, 0, 1, 1, 1]), pl.Series([0.1, 0.1, 0.4, 0.35, 0.8, 0.7])))
    assert gini(TARGET, PREDICTION, pl.Series([1.0] * 5)) == pytest.approx(gini(TARGET, PREDICTION))


def test_pandas_gives_the_same_float():
    assert gini(TARGET.to_pandas(), PREDICTION.to_pandas()) == pytest.approx(gini(TARGET, PREDICTION))
    assert roc_auc(TARGET.to_pandas(), PREDICTION.to_pandas()) == pytest.approx(roc_auc(TARGET, PREDICTION))


def test_lengths_must_match():
    with pytest.raises(ValueError, match="same length"):
        gini(TARGET, PREDICTION[:3])
