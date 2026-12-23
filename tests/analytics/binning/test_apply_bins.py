"""`apply_bins` maps values to the WOE, label or index of their bin, the same for every input type and as a step."""
import math
import re

import pandas as pd
import polars as pl
import pytest

from decikit.analytics.binning import apply_bins
from decikit.pipeline.steps.scorecard import BinsStep
from decikit.types.bins import Bin, Bins
from tests.testing import Parameters, TestCase

BINS = Bins.from_cuts([600, 650], special_values=[-999], feature="score").with_woe([-1.0, 0.0, 1.0, 2.0, 3.0])
TIERS = Bins.from_categories(["gold", ["silver", "bronze"]], feature="tier").with_woe([0.5, -0.5, 0.0])

test = TestCase(apply_bins)

test.add_test(
    name="woe_per_bin",
    description="Each value takes its interval's WOE; the edge belongs to the lower bin (closed right).",
    parameters=Parameters(feature={"score": [550, 600, 601, 650, 700]}, bins=BINS),
    expected={"score": [-1.0, -1.0, 0.0, 0.0, 1.0]},
)

test.add_test(
    name="special_value_is_its_own_bin",
    description="-999 is matched exactly, never as part of the lowest interval (Credit Crate's v, v+1 edges did).",
    parameters=Parameters(feature={"score": [-999, -998]}, bins=BINS),
    expected={"score": [2.0, -1.0]},
)

test.add_test(
    name="missing_is_its_own_bin",
    description="A null takes the missing bin's WOE.",
    parameters=Parameters(feature={"score": [None, 620]}, bins=BINS),
    expected={"score": [3.0, 0.0]},
)

test.add_test(
    name="index_per_bin",
    description="to='index' gives the position of the bin in Bins.",
    parameters=Parameters(feature={"score": [550, 620, 700, -999, None]}, bins=BINS, to="index"),
    expected={"score": [0, 1, 2, 3, 4]},
)

test.add_test(
    name="categories",
    description="A level takes the WOE of its group; an unseen level goes to the missing bin.",
    parameters=Parameters(feature={"tier": ["gold", "bronze", "platinum", None]}, bins=TIERS),
    expected={"tier": [0.5, -0.5, 0.0, 0.0]},
)


def test_a_label_output_is_an_enum_in_bin_order():
    out = apply_bins(pl.Series("score", [700, 550, None]), BINS, to="bin")

    assert out.dtype == pl.Enum(BINS.labels)
    assert out.to_list() == ["(650, inf]", "(-inf, 600]", "missing"]
    assert apply_bins(620, BINS, to="bin") == "(600, 650]"


def test_nan_is_missing():
    assert apply_bins(pl.Series("score", [math.nan]), BINS).to_list() == [3.0]
    assert apply_bins(math.nan, BINS) == 3.0
    assert apply_bins(pd.Series([math.nan], name="score"), BINS).tolist() == [3.0]


def test_nan_without_a_missing_bin_is_null_and_nan_handling_error_raises():
    bins = Bins(feature="score", bins=[{"upper_bound": 600}, {"lower_bound": 600}]).with_woe([-1.0, 1.0])

    assert apply_bins(pl.Series("score", [math.nan, 700.0, None]), bins).to_list() == [None, 1.0, None]
    with pytest.raises(Exception, match="'score' holds a NaN"):
        apply_bins(pl.Series("score", [700.0, math.nan]), BINS, nan_handling="error")
    with pytest.raises(ValueError, match="NaN"):
        apply_bins(math.nan, BINS, nan_handling="error")
    assert apply_bins(None, BINS, nan_handling="error") == 3.0


def test_the_bins_step_gives_apply_bins_answers_for_nan():
    df = pl.DataFrame({"score": [550.0, math.nan, None, 700.0]})

    for to in ("woe", "index"):
        step = apply_bins.bind(bins=BINS, to=to).run(df)[f"score_{to}"].to_list()
        assert step == pytest.approx(df.select(apply_bins(pl.col("score"), BINS, to=to))["score"].to_list())
    with pytest.raises(ValueError, match="input 'score' is NaN"):
        apply_bins.bind(bins=BINS, nan_handling="error").run(df)


def test_left_closed_bins_put_the_edge_in_the_upper_bin():
    bins = Bins.from_cuts([600], closed="left").with_woe([1.0, 2.0, 0.0])

    assert apply_bins(pl.Series("x", [599, 600]), bins).to_list() == [1.0, 2.0]
    assert apply_bins(600, bins) == 2.0


@pytest.mark.parametrize("closed", ["right", "left"])
@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float32])
def test_a_short_float_column_is_compared_with_the_exact_cut(dtype, closed):
    cuts = [k / 100 for k in range(1, 100)]
    bins = Bins.from_cuts(cuts, closed=closed, feature="rate")
    rates = pl.Series("rate", cuts, dtype=dtype)
    expected = [apply_bins(v, bins, to="index") for v in rates.to_list()]

    assert apply_bins(rates, bins, to="index").to_list() == expected
    assert apply_bins(rates.cast(pl.Float64), bins, to="index").to_list() == expected
    assert apply_bins(rates.to_pandas(), bins, to="index").to_list() == expected


def test_categorical_and_boolean_columns_match_string_levels():
    flags = Bins.from_categories(["true", "false"]).with_woe([1.0, -1.0, 0.0])

    assert apply_bins(pl.Series("tier", ["gold", "silver"], dtype=pl.Categorical), TIERS).to_list() == [0.5, -0.5]
    assert apply_bins(pl.Series("flag", [True, False, None]), flags).to_list() == [1.0, -1.0, 0.0]


def test_pandas_keeps_name_and_index():
    out = apply_bins(pd.Series([550, 700], name="score", index=[10, 20]), BINS)

    assert (out.name, list(out.index), out.tolist()) == ("score", [10, 20], [-1.0, 1.0])


def test_woe_needs_fitted_bins():
    with pytest.raises(ValueError, match="have no WOE"):
        apply_bins(pl.Series("x", [1]), Bins.from_cuts([0]))


def test_the_unfitted_woe_error_names_each_bin_by_its_label():
    bins = Bins(feature="age", bins=[Bin(upper_bound=25), Bin(lower_bound=25)])
    named = re.escape("bins ['(-inf, 25]', '(25, inf]'] have no WOE")

    with pytest.raises(ValueError, match=named):
        apply_bins(pl.Series("age", [1.0]), bins)
    with pytest.raises(ValueError, match=named):
        BinsStep.from_bins(bins)


def test_bind_makes_a_bins_step_that_matches_the_expression():
    df = pl.DataFrame({"score": [550.0, 600.0, 620.0, 700.0, -999.0, None]})

    step = apply_bins.bind(bins=BINS)

    assert type(step) is BinsStep
    assert step.run(df)["score_woe"].to_list() == apply_bins(df["score"], BINS).to_list()
    assert apply_bins.bind(bins=BINS, to="index").run(df)["score_index"].to_list() == [0, 0, 1, 2, 3, 4]
