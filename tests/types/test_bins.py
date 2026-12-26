"""`Bins.from_cuts` and `Bins.from_categories` build valid bins, with each special value and missing in a bin of its own."""
import math

import pytest

from decikit.types.bins import Bin, Bins, ScoredBins
from decikit.types.variables import MISSING_VALUE, SpecialValue


def test_cuts_make_intervals_labelled_as_polars_cut_labels_them():
    bins = Bins.from_cuts([600, 650.5])

    assert bins.labels == ("(-inf, 600]", "(600, 650.5]", "(650.5, inf]", "missing")
    assert [b.kind for b in bins.bins] == ["interval", "interval", "interval", "special"]
    assert bins.bins[-1].special == MISSING_VALUE


def test_left_closed_cuts_are_labelled_left_closed():
    assert Bins.from_cuts([1], closed="left").labels == ("[-inf, 1)", "[1, inf)", "missing")


def test_cuts_are_sorted_and_deduplicated_without_changing_the_callers_list():
    cuts = [40, 25, 40]

    bins = Bins.from_cuts(cuts)

    assert cuts == [40, 25, 40]
    assert bins.labels[:3] == ("(-inf, 25]", "(25, 40]", "(40, inf]")


def test_no_cuts_is_one_interval_over_every_number():
    assert Bins.from_cuts([]).labels == ("(-inf, inf]", "missing")


def test_each_special_value_gets_its_own_bin_before_missing():
    no_bureau = SpecialValue(name="no_bureau", code=-998)

    bins = Bins.from_cuts([0], special_values=[-999, no_bureau])

    assert bins.labels == ("(-inf, 0]", "(0, inf]", "-999", "no_bureau", "missing")
    assert [b.special.code for b in bins.bins[2:]] == [-999, -998, None]


def test_a_missing_special_value_given_is_not_added_twice():
    bins = Bins.from_cuts([0], special_values=[SpecialValue(name="null", code=None)])

    assert bins.labels == ("(-inf, 0]", "(0, inf]", "null")


def test_labels_replace_the_interval_labels():
    assert Bins.from_cuts([25], labels=["young", "old"]).labels == ("young", "old", "missing")
    with pytest.raises(ValueError, match="1 cuts make 2 interval bins, but 3 labels"):
        Bins.from_cuts([25], labels=["a", "b", "c"])


def test_category_groups_make_one_bin_each():
    bins = Bins.from_categories(["gold", ["silver", "bronze"]], feature="tier")

    assert bins.labels == ("gold", "silver, bronze", "missing")
    assert bins.bins[1].categories == ("silver", "bronze")
    assert bins.feature == "tier"


def test_the_null_bin_gives_way_to_a_label_already_called_missing():
    assert Bins.from_cuts([0], special_values=["missing"]).labels[2:] == ("missing", "missing (null)")
    assert Bins.from_categories(["missing", "gold"]).labels == ("missing", "gold", "missing (null)")


def test_a_number_and_a_text_that_read_alike_get_labels_that_tell_them_apart():
    assert Bins.from_cuts([0], special_values=[-999, "-999"]).labels[2:] == ("-999", "-999 (text)", "missing")
    assert Bins.from_cuts([0], special_values=["-999", -999]).labels[2:] == ("-999", "-999 (number)", "missing")
    assert Bins.from_categories(["-999", "a"], special_values=[-999]).labels == ("-999", "a", "-999 (number)", "missing")
    assert Bins.from_categories([1, "1"]).labels == ("1", "1 (text)", "missing")


@pytest.mark.parametrize("groups, labels", [
    ([["a", "b"], "a, b"], ("a, b (group)", "a, b")),
    ([["a", "b"], "a, b", "a, b (group)"], ("a, b (group) (group)", "a, b", "a, b (group)")),
    ([["a, b", "c"], ["a", "b, c"]], ("a, b, c", "a, b, c (group)")),
])
def test_a_group_that_reads_like_another_bin_gives_way_to_it(groups, labels):
    assert Bins.from_categories(groups).labels == (*labels, "missing")


def test_a_label_the_user_chose_is_kept_and_the_automatic_one_gives_way():
    no_hit = SpecialValue(name="no_hit", code=-999)

    assert Bins.from_cuts([0], [-1], labels=["-1", "above"]).labels == ("-1", "above", "-1 (number)", "missing")
    assert Bins.from_categories(["no_hit", "x"], [no_hit]).labels == ("no_hit (text)", "x", "no_hit", "missing")
    assert Bins.from_categories(["missing", "x"], [MISSING_VALUE]).labels == ("missing (text)", "x", "missing")


def test_two_bins_the_user_gave_one_label_are_refused():
    with pytest.raises(ValueError, match="label 'n' is on more than one bin"):
        Bins.from_cuts([0], labels=["n", "n"])
    with pytest.raises(ValueError, match="label 'n' is on more than one bin"):
        Bins.from_cuts([0], [SpecialValue(name="n", code=1), SpecialValue(name="n", code=2)])


def test_a_special_value_given_twice_is_refused():
    with pytest.raises(ValueError, match="-999.* is in more than one bin"):
        Bins.from_cuts([0], [-999, -999.0])


def test_bins_built_without_labels_get_different_ones():
    assert Bins(bins=[Bin(categories=("a", "b")), Bin(categories=("a, b",))]).labels == ("a, b (group)", "a, b")
    assert Bins(bins=[Bin(categories=("missing",)), Bin(special=MISSING_VALUE)]).labels == ("missing", "missing (null)")
    assert Bins(bins=[Bin(), Bin(label="(-inf, inf]", special=MISSING_VALUE)]).labels == ("(-inf, inf] (interval)", "(-inf, inf]")


def test_a_level_in_two_groups_is_refused():
    with pytest.raises(ValueError, match="more than one bin"):
        Bins.from_categories(["gold", ["gold", "silver"]])


def test_with_woe_sets_the_woe_of_every_bin_on_a_copy():
    bins = Bins.from_cuts([0])

    fitted = bins.with_woe([-0.5, 0.25, 0.0])

    assert [b.woe for b in fitted.bins] == [-0.5, 0.25, 0.0]
    assert all(b.woe is None for b in bins.bins)


def test_built_bins_round_trip_through_json():
    bins = Bins.from_cuts([25.5, 40], special_values=[-999], feature="age")

    assert Bins.load(bins.to_json()) == bins


def test_non_finite_woe_survives_json_and_yaml_round_trips(tmp_path):
    bins = Bins.from_cuts([25, 40]).with_woe([-math.inf, 0.5, math.inf, 0.0])

    assert Bins.load(bins.to_json()) == bins
    bins.save(tmp_path / "b.yaml")
    assert Bins.load(tmp_path / "b.yaml") == bins


@pytest.mark.parametrize("name", ["b.json", "b.bins", "b"])
def test_a_file_saved_under_any_other_suffix_loads_back_as_saved(tmp_path, name):
    bins = Bins.from_categories([[1e20, 2], ["x"]], feature="code").with_woe([-math.inf, 0.5, 0.0])

    bins.save(tmp_path / name)
    assert Bins.load(tmp_path / name) == bins


SCORED = {"bins": [{"upper_bound": 40.0, "woe": 0.1, "points": 5.0}, {"lower_bound": 40.0, "woe": 0.2, "points": 7.0}],
          "pdo": 20.0, "base_score": 600.0, "base_odds": 50.0}


@pytest.mark.parametrize("key", ["pdo", "base_score", "base_odds", "default_points", "woe", "points", "upper_bound"])
@pytest.mark.parametrize("value", [True, "20"])
def test_a_number_in_a_bins_document_is_never_read_from_text_or_a_bool(key, value):
    first, second = SCORED["bins"]
    doc = {**SCORED, key: value} if key not in first else {**SCORED, "bins": [{**first, key: value}, second]}

    with pytest.raises(ValueError, match=f"{value!r} is not a number"):
        ScoredBins.model_validate(doc)


def test_a_category_keeps_the_kind_the_document_gave_it():
    assert Bin(categories=("1", 1, 1.5)).categories == ("1", 1, 1.5)
    with pytest.raises(ValueError, match="True is not a number"):
        Bin(categories=(True,))
