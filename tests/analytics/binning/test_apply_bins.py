"""`apply_bins` maps every feature of a table to the WOE, label or index of its bin, the same for every input type and as a step."""
import math
import re

import pandas as pd
import polars as pl
import pytest

from decikit.analytics.binning import apply_bins
from decikit.analytics.binning import BinsStep
from decikit.types.bins import Bin, Bins, FeatureBins
from tests.testing import Parameters, TestCase

BINS = FeatureBins.from_cuts([600, 650], special_values=[-999], feature="score").with_woe([-1.0, 0.0, 1.0, 2.0, 3.0])
TIERS = FeatureBins.from_categories(["gold", ["silver", "bronze"]], feature="tier").with_woe([0.5, -0.5, 0.0])
BOTH = Bins.of(BINS, TIERS)

test = TestCase(apply_bins)

test.add_test(
    name="woe_per_bin",
    description="Each value takes its interval's WOE; the edge belongs to the lower bin (closed right).",
    parameters=Parameters(data={"score": [550, 600, 601, 650, 700]}, bins=BOTH),
    expected={"score": [-1.0, -1.0, 0.0, 0.0, 1.0]},
)

test.add_test(
    name="special_value_is_its_own_bin",
    description="-999 is matched exactly, never as part of the lowest interval (Credit Crate's v, v+1 edges did).",
    parameters=Parameters(data={"score": [-999, -998]}, bins=BOTH),
    expected={"score": [2.0, -1.0]},
)

test.add_test(
    name="missing_is_its_own_bin",
    description="A null takes the missing bin's WOE.",
    parameters=Parameters(data={"score": [None, 620]}, bins=BOTH),
    expected={"score": [3.0, 0.0]},
)

test.add_test(
    name="index_per_bin",
    description="to='index' gives the position of the bin in the feature's bins.",
    parameters=Parameters(data={"score": [550, 620, 700, -999, None]}, bins=BOTH, to="index"),
    expected={"score": [0, 1, 2, 3, 4]},
)

test.add_test(
    name="categories",
    description="A level takes the WOE of its group; an unseen level goes to the missing bin.",
    parameters=Parameters(data={"tier": ["gold", "bronze", "platinum", None]}, bins=BOTH),
    expected={"tier": [0.5, -0.5, 0.0, 0.0]},
)


def _one(bins: FeatureBins) -> Bins:
    return Bins.of(bins) if bins.feature else Bins.of(x=bins)


def test_a_label_output_is_an_enum_in_bin_order():
    out = apply_bins(pl.Series("score", [700, 550, None]), BOTH, to="bin")

    assert out.dtype == pl.Enum(BINS.labels)
    assert out.to_list() == ["(650, inf]", "(-inf, 600]", "missing"]
    assert apply_bins({"score": 620}, BOTH, to="bin") == {"score": "(600, 650]"}


def test_a_frame_maps_every_column_in_place_by_its_bins():
    df = pl.DataFrame({"tier": ["gold", None], "score": [550, 700]})

    out = apply_bins(df, BOTH)

    assert out.columns == ["tier", "score"]
    assert out.to_dict(as_series=False) == {"tier": [0.5, 0.0], "score": [-1.0, 1.0]}
    assert apply_bins(df.lazy(), BOTH, to="index").collect().to_dict(as_series=False) == {"tier": [0, 2], "score": [0, 2]}


def test_a_feature_in_bins_but_not_in_the_data_is_skipped():
    assert apply_bins(pl.DataFrame({"score": [550]}), BOTH)["score"].to_list() == [-1.0]
    assert apply_bins({"tier": "gold"}, BOTH) == {"tier": 0.5}


def test_a_record_maps_every_key_and_keeps_its_order():
    assert apply_bins({"tier": "silver", "score": -999}, BOTH) == {"tier": -0.5, "score": 2.0}
    assert apply_bins({"score": None, "tier": None}, BOTH, to="index") == {"score": 4, "tier": 2}


def test_a_pandas_frame_keeps_its_index_and_columns():
    df = pd.DataFrame({"score": [550, math.nan], "tier": ["gold", "bronze"]}, index=[10, 20])

    out = apply_bins(df, BOTH)

    assert (list(out.columns), list(out.index)) == (["score", "tier"], [10, 20])
    assert out.to_dict(orient="list") == {"score": [-1.0, 3.0], "tier": [0.5, -0.5]}


@pytest.mark.parametrize("data, what", [
    (pl.DataFrame({"score": [1], "bad": [0], "id": [1]}), "columns ['bad', 'id']"),
    (pl.LazyFrame({"bad": [0]}), "columns ['bad']"),
    (pd.DataFrame({"bad": [0]}), "columns ['bad']"),
    ({"score": 1, "bad": 0}, "keys ['bad']"),
    (pl.Series("bad", [0]), "series ['bad']"),
    (pd.Series([0], name="bad"), "series ['bad']"),
], ids=["frame", "lazy", "pandas-frame", "record", "series", "pandas-series"])
def test_a_column_without_bins_raises_naming_it_and_the_binned_features(data, what):
    message = re.escape(f"apply_bins has no bins for {what}; the Bins holds ['score', 'tier']")

    with pytest.raises(ValueError, match=message):
        apply_bins(data, BOTH)


def test_a_series_without_a_name_raises():
    with pytest.raises(ValueError, match="has none; name it after its feature"):
        apply_bins(pl.Series([1]), BOTH)
    with pytest.raises(ValueError, match="has none; name it after its feature"):
        apply_bins(pd.Series([1]), BOTH)


def test_nan_is_missing():
    assert apply_bins(pl.Series("score", [math.nan]), BOTH).to_list() == [3.0]
    assert apply_bins({"score": math.nan}, BOTH) == {"score": 3.0}
    assert apply_bins(pd.Series([math.nan], name="score"), BOTH).tolist() == [3.0]


def test_nan_without_a_missing_bin_is_null_and_nan_handling_error_raises_naming_the_feature():
    bins = Bins.of(FeatureBins(feature="score", bins=[{"upper_bound": 600}, {"lower_bound": 600}]).with_woe([-1.0, 1.0]))

    assert apply_bins(pl.Series("score", [math.nan, 700.0, None]), bins).to_list() == [None, 1.0, None]
    assert apply_bins({"score": math.nan}, bins) == {"score": None}
    with pytest.raises(Exception, match="'score' holds a NaN"):
        apply_bins(pl.Series("score", [700.0, math.nan]), BOTH, nan_handling="error")
    with pytest.raises(Exception, match="'score' holds a NaN"):
        apply_bins(pl.DataFrame({"tier": ["gold"], "score": [math.nan]}), BOTH, nan_handling="error")
    with pytest.raises(ValueError, match="'score' is NaN"):
        apply_bins({"score": math.nan}, BOTH, nan_handling="error")
    assert apply_bins({"score": None}, BOTH, nan_handling="error") == {"score": 3.0}


def test_the_bins_step_gives_apply_bins_answers_for_nan():
    df = pl.DataFrame({"score": [550.0, math.nan, None, 700.0]})
    bins = Bins.of(BINS)

    for to in ("woe", "index"):
        step = apply_bins.bind(bins=bins, to=to).run(df)[f"score_{to}"].to_list()
        assert step == pytest.approx(apply_bins(df, bins, to=to)["score"].to_list())
    with pytest.raises(ValueError, match="input 'score' is NaN"):
        apply_bins.bind(bins=bins, nan_handling="error").run(df)


def test_left_closed_bins_put_the_edge_in_the_upper_bin():
    bins = _one(FeatureBins.from_cuts([600], closed="left").with_woe([1.0, 2.0, 0.0]))

    assert apply_bins(pl.Series("x", [599, 600]), bins).to_list() == [1.0, 2.0]
    assert apply_bins({"x": 600}, bins) == {"x": 2.0}


def test_categorical_and_boolean_columns_match_string_levels():
    flags = FeatureBins.from_categories(["true", "false"], feature="flag").with_woe([1.0, -1.0, 0.0])
    bins = Bins.of(TIERS, flags)

    assert apply_bins(pl.Series("tier", ["gold", "silver"], dtype=pl.Categorical), bins).to_list() == [0.5, -0.5]
    assert apply_bins(pl.Series("flag", [True, False, None]), bins).to_list() == [1.0, -1.0, 0.0]
    assert apply_bins({"flag": True}, bins) == {"flag": 1.0}


def test_pandas_keeps_name_and_index():
    out = apply_bins(pd.Series([550, 700], name="score", index=[10, 20]), BOTH)

    assert (out.name, list(out.index), out.tolist()) == ("score", [10, 20], [-1.0, 1.0])


def test_woe_needs_fitted_bins():
    with pytest.raises(ValueError, match="have no WOE"):
        apply_bins(pl.Series("x", [1]), _one(FeatureBins.from_cuts([0])))


def test_the_unfitted_woe_error_names_each_bin_by_its_label():
    bins = Bins.of(FeatureBins(feature="age", bins=[Bin(upper_bound=25), Bin(lower_bound=25)]))
    named = re.escape("bins ['(-inf, 25]', '(25, inf]'] have no WOE")

    with pytest.raises(ValueError, match=named):
        apply_bins(pl.Series("age", [1.0]), bins)
    with pytest.raises(ValueError, match=named):
        BinsStep.from_bins(bins)


def test_bind_makes_a_bins_step_that_matches_the_frame():
    df = pl.DataFrame({"score": [550.0, 600.0, 620.0, 700.0, -999.0, None]})
    bins = Bins.of(BINS)

    step = apply_bins.bind(bins=bins)

    assert type(step) is BinsStep
    assert step.run(df)["score_woe"].to_list() == apply_bins(df, bins)["score"].to_list()
    assert apply_bins.bind(bins=bins, to="index").run(df)["score_index"].to_list() == [0, 0, 1, 2, 3, 4]


def test_a_bins_step_maps_every_feature_like_apply_bins_on_the_frame_and_the_record():
    df = pl.DataFrame({"score": [550.0, -999.0, None, 700.0], "tier": ["gold", "bronze", None, "platinum"]})

    step = apply_bins.bind(bins=BOTH)
    out = step.run(df)

    assert step.outputs == ("score_woe", "tier_woe")
    expected = apply_bins(df, BOTH)
    assert out["score_woe"].to_list() == expected["score"].to_list()
    assert out["tier_woe"].to_list() == expected["tier"].to_list()
    record = df.row(0, named=True)
    assert apply_bins(record, BOTH) == {"score": out["score_woe"][0], "tier": out["tier_woe"][0]}


def test_a_bins_step_takes_a_bins_not_one_feature_bins():
    with pytest.raises(TypeError, match=re.escape("wrap it: Bins.of(bins)")):
        BinsStep.from_bins(BINS)
