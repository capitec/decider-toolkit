"""`FeatureBins` build valid bins, with each special value and missing in a bin of its own; `Bins` and `Scorecard` hold many."""
import math

import pytest

from decikit.types.bins import Bins, FeatureBins, Scorecard
from decikit.types.variables import MISSING_VALUE, SpecialValue


def test_cuts_make_intervals_labelled_as_polars_cut_labels_them():
    bins = FeatureBins.from_cuts([600, 650.5])

    assert bins.labels == ("(-inf, 600]", "(600, 650.5]", "(650.5, inf]", "missing")
    assert [b.kind for b in bins.bins] == ["interval", "interval", "interval", "special"]
    assert bins.bins[-1].special == MISSING_VALUE


def test_left_closed_cuts_are_labelled_left_closed():
    assert FeatureBins.from_cuts([1], closed="left").labels == ("[-inf, 1)", "[1, inf)", "missing")


def test_cuts_are_sorted_and_deduplicated_without_changing_the_callers_list():
    cuts = [40, 25, 40]

    bins = FeatureBins.from_cuts(cuts)

    assert cuts == [40, 25, 40]
    assert bins.labels[:3] == ("(-inf, 25]", "(25, 40]", "(40, inf]")


def test_no_cuts_is_one_interval_over_every_number():
    assert FeatureBins.from_cuts([]).labels == ("(-inf, inf]", "missing")


def test_each_special_value_gets_its_own_bin_before_missing():
    no_bureau = SpecialValue(name="no_bureau", code=-998)

    bins = FeatureBins.from_cuts([0], special_values=[-999, no_bureau])

    assert bins.labels == ("(-inf, 0]", "(0, inf]", "-999", "no_bureau", "missing")
    assert [b.special.code for b in bins.bins[2:]] == [-999, -998, None]


def test_a_missing_special_value_given_is_not_added_twice():
    bins = FeatureBins.from_cuts([0], special_values=[SpecialValue(name="null", code=None)])

    assert bins.labels == ("(-inf, 0]", "(0, inf]", "null")


def test_labels_replace_the_interval_labels():
    assert FeatureBins.from_cuts([25], labels=["young", "old"]).labels == ("young", "old", "missing")
    with pytest.raises(ValueError, match="1 cuts make 2 interval bins, but 3 labels"):
        FeatureBins.from_cuts([25], labels=["a", "b", "c"])


def test_category_groups_make_one_bin_each():
    bins = FeatureBins.from_categories(["gold", ["silver", "bronze"]], feature="tier")

    assert bins.labels == ("gold", "silver, bronze", "missing")
    assert bins.bins[1].categories == ("silver", "bronze")
    assert bins.feature == "tier"


def test_the_null_bin_gives_way_to_a_label_already_called_missing():
    assert FeatureBins.from_cuts([0], special_values=["missing"]).labels[2:] == ("missing", "missing (null)")
    assert FeatureBins.from_categories(["missing", "gold"]).labels == ("missing", "gold", "missing (null)")


def test_a_level_in_two_groups_is_refused():
    with pytest.raises(ValueError, match="more than one bin"):
        FeatureBins.from_categories(["gold", ["gold", "silver"]])


def test_with_woe_sets_the_woe_of_every_bin_on_a_copy():
    bins = FeatureBins.from_cuts([0])

    fitted = bins.with_woe([-0.5, 0.25, 0.0])

    assert [b.woe for b in fitted.bins] == [-0.5, 0.25, 0.0]
    assert all(b.woe is None for b in bins.bins)


def test_built_bins_round_trip_through_json():
    bins = FeatureBins.from_cuts([25.5, 40], special_values=[-999], feature="age")

    assert FeatureBins.load(bins.to_json()) == bins


def test_non_finite_woe_survives_json_and_yaml_round_trips(tmp_path):
    bins = FeatureBins.from_cuts([25, 40]).with_woe([-math.inf, 0.5, math.inf, 0.0])

    assert FeatureBins.load(bins.to_json()) == bins
    bins.save(tmp_path / "b.yaml")
    assert FeatureBins.load(tmp_path / "b.yaml") == bins


@pytest.mark.parametrize("name", ["b.json", "b.bins", "b"])
def test_a_file_saved_under_any_other_suffix_loads_back_as_saved(tmp_path, name):
    bins = FeatureBins.from_categories([[1e20, 2], ["x"]], feature="code").with_woe([-math.inf, 0.5, 0.0])

    bins.save(tmp_path / name)
    assert FeatureBins.load(tmp_path / name) == bins


def test_with_points_sets_the_points_of_every_bin_on_a_copy():
    bins = FeatureBins.from_cuts([0])

    scored = bins.with_points([5, 10, 0])

    assert [b.points for b in scored.bins] == [5.0, 10.0, 0.0]
    assert all(b.points is None for b in bins.bins)


def test_a_collection_reads_as_a_dict_of_bins_by_feature():
    age, income = FeatureBins.from_cuts([25], feature="age"), FeatureBins.from_cuts([1000])

    collection = Bins.of(age, income=income)

    assert list(collection) == ["age", "income"] and len(collection) == 2 and "age" in collection
    assert collection["age"] == age
    assert collection["income"].feature == "income"
    assert dict(collection.items()) == {"age": age, "income": collection["income"]}


def test_a_collection_round_trips_through_one_file(tmp_path):
    collection = Bins.of(FeatureBins.from_cuts([25], feature="age"), FeatureBins.from_cuts([1000], feature="income"))

    collection.save(tmp_path / "collection.json")

    assert Bins.load(tmp_path / "collection.json") == collection


def test_a_collection_refuses_bins_filed_under_another_feature():
    with pytest.raises(ValueError, match="are for feature 'age'"):
        Bins(features={"income": FeatureBins.from_cuts([25], feature="age")})


def test_a_collection_refuses_unnamed_or_repeated_features():
    with pytest.raises(ValueError, match="have no feature"):
        Bins.of(FeatureBins.from_cuts([25]))
    with pytest.raises(ValueError, match="more than one FeatureBins"):
        Bins.of(FeatureBins.from_cuts([25], feature="age"), age=FeatureBins.from_cuts([30]))


def test_a_scorecard_needs_points_in_every_bin():
    with pytest.raises(ValueError, match="have no points"):
        Scorecard.of(age=FeatureBins.from_cuts([25]))


def test_a_scorecards_model_fields_are_all_set_or_none():
    scored = FeatureBins.from_cuts([25]).with_points([5, 10, 0])

    assert Scorecard.of(age=scored).pdo is None
    with pytest.raises(ValueError, match="or none"):
        Scorecard(features={"age": scored}, pdo=20)


def test_a_scorecards_default_points_are_for_its_own_features():
    scored = FeatureBins.from_cuts([25]).with_points([5, 10, 0])

    with pytest.raises(ValueError, match="no bins for"):
        Scorecard(features={"age": scored}, default_points={"income": 1.0})
