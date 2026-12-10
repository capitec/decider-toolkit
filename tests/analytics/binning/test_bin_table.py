"""`bin_table` gives Credit Crate's `iv_table` numbers, every bin of `Bins`, weights and the long table of a frame."""
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from decikit.analytics.binning import bin_table
from decikit.types.bins import Bins

DATA = pl.read_csv(Path(__file__).parents[1] / "resources" / "iv_table_test_data.csv")
SCORES = pl.DataFrame({"credit_score": [580, 620, 680, 720, 750, 800], "default_rate": [1, 1, 0, 0, 0, 0]})


def test_the_numbers_are_credit_crates_iv_table():
    # Credit Crate: iv_table(df["age"], df["default"], [29, 38, 48])
    table = bin_table(DATA["age"], DATA["default"], [29, 38, 48])

    assert table["bin"].cast(pl.String).to_list() == ["(-inf, 29]", "(29, 38]", "(38, 48]", "(48, inf]", "missing"]
    assert table["goods"].to_list() == [6, 1, 2, 3, 0]
    assert table["bads"].to_list() == [0, 4, 2, 2, 0]
    assert table["woe"].to_list()[:4] == pytest.approx([2.179287, -1.484275, -0.385662, -0.04919], abs=1e-6)
    assert table["iv"].to_list()[:4] == pytest.approx([1.089643, 0.618448, 0.032139, 0.0], abs=1e-6)


def test_docstring_example():
    table = bin_table(SCORES["credit_score"], SCORES["default_rate"], bins=[600, 650, 700, 750])

    assert table.columns == ["bin", "count", "count_share", "goods", "bads", "bad_rate", "woe", "iv"]
    assert table["woe"].to_list() == pytest.approx([-1.686399, -1.686399, 0.510826, 1.021651, 0.510826, 0.0], abs=1e-6)
    assert table["count_share"].sum() == pytest.approx(1.0)


def test_every_bin_is_reported_and_an_empty_bin_is_neutral():
    table = bin_table(SCORES["credit_score"], SCORES["default_rate"], bins=[100, 200])

    assert table["count"].to_list() == [0, 0, 6, 0]
    assert table["woe"][0] == 0.0 and table["woe"][-1] == 0.0
    assert table["bad_rate"][0] is None


def test_missing_values_are_counted_in_the_missing_bin():
    table = bin_table(pl.Series("x", [1, None, None]), pl.Series("t", [0, 1, 0]), [5])

    assert table.filter(pl.col("bin") == "missing").select("goods", "bads").row(0) == (1, 1)


def test_rows_with_a_missing_target_are_left_out():
    table = bin_table(pl.Series("x", [1, 2, 3]), pl.Series("t", [0, None, 1]), [5])

    assert table["count"].sum() == 2


def test_special_values_travel_inside_bins():
    bins = Bins.from_cuts([5], special_values=[-999])

    table = bin_table(pl.Series("x", [-999, 1, 9]), pl.Series("t", [1, 0, 0]), bins)

    assert table.filter(pl.col("bin") == "-999")["bads"].to_list() == [1]
    assert table.filter(pl.col("bin") == "(-inf, 5]")["count"].to_list() == [1]


def test_a_weight_of_two_counts_a_row_twice():
    feature, target = pl.Series("x", [1, 2, 8, 9]), pl.Series("t", [1, 0, 0, 1])

    weighted = bin_table(feature, target, [5], weight=pl.Series([2.0, 1.0, 1.0, 1.0]))
    duplicated = bin_table(pl.Series("x", [1, 1, 2, 8, 9]), pl.Series("t", [1, 1, 0, 0, 1]), [5])

    counted = ["bin", "count", "count_share", "goods", "bads", "bad_rate"]
    assert_frame_equal(weighted.select(counted), duplicated.select(counted), check_dtypes=False)
    assert_frame_equal(bin_table(feature, target, [5], weight=pl.Series([1.0] * 4)),
                       bin_table(feature, target, [5]), check_dtypes=False)


def test_the_woe_depends_only_on_relative_weights():
    uneven = pl.Series([1.0 + i % 3 for i in range(len(DATA))])
    table = bin_table(DATA["age"], DATA["default"], [29, 38, 48], uneven)

    for scale in (1e-3, 1 / uneven.sum(), 1e6):
        scaled = bin_table(DATA["age"], DATA["default"], [29, 38, 48], uneven * scale)
        assert scaled["woe"].to_list() == pytest.approx(table["woe"].to_list())
        assert scaled["iv"].to_list() == pytest.approx(table["iv"].to_list())


def test_a_weight_equal_within_each_class_gives_the_unweighted_woe():
    downsampled_goods = pl.Series([10.0 if bad == 0 else 1.0 for bad in DATA["default"]])

    weighted = bin_table(DATA["age"], DATA["default"], [29, 38, 48], downsampled_goods)
    plain = bin_table(DATA["age"], DATA["default"], [29, 38, 48])

    assert weighted["woe"].to_list() == pytest.approx(plain["woe"].to_list())
    assert weighted["iv"].to_list() == pytest.approx(plain["iv"].to_list())


def test_pandas_gives_pandas():
    table = bin_table(DATA["age"].to_pandas(), DATA["default"].to_pandas(), [29, 38, 48])

    assert isinstance(table, pd.DataFrame)
    assert table["goods"].tolist() == [6, 1, 2, 3, 0]


def test_a_dict_of_bins_gives_one_long_table_with_a_feature_column():
    bins = {"age": Bins.from_cuts([29, 38, 48]), "salary": Bins.from_cuts([20000, 40000])}

    table = bin_table(DATA, target="default", bins=bins)

    assert table.columns[:2] == ["feature", "bin"]
    assert table["feature"].to_list() == ["age"] * 5 + ["salary"] * 4
    # Credit Crate: iv_table(df["salary"], df["default"], [20000, 40000])
    assert table.filter(pl.col("feature") == "salary")["woe"].to_list()[:3] == pytest.approx(
        [0.71295, 2.012233, -0.653926], abs=1e-6)
    assert_frame_equal(bin_table(DATA.lazy(), target="default", bins=bins), table)
    assert isinstance(bin_table(DATA.to_pandas(), target="default", bins=bins), pd.DataFrame)


def test_the_cut_list_passed_in_is_not_changed():
    cuts = [48, 29, 38]

    bin_table(DATA["age"], DATA["default"], cuts)

    assert cuts == [48, 29, 38]
