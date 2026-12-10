import math

import pandas as pd
import polars as pl
import pytest

from decikit.analytics.profiling import describe_numeric

DATA = pl.DataFrame({
    "x": [1.0, 2.0, 3.0, 4.0, 10.0, None, 7.0, 7.0],
    "y": [3, 1, 4, 1, 5, 9, 2, 6],
    "name": list("abcdefgh"),
})


def row(frame: pl.DataFrame, feature: str) -> dict:
    return frame.filter(pl.col("feature") == feature).to_dicts()[0]


def test_matches_credit_crate_on_the_statistics_that_did_not_change():
    # Reference values from describe_continues on the same frame.
    x = row(describe_numeric(DATA), "x")
    y = row(describe_numeric(DATA), "y")

    assert (x["count"], x["missing_count"]) == (7, 1)
    assert (x["mean"], x["median"], x["min"], x["max"]) == (pytest.approx(34 / 7), 4.0, 1.0, 10.0)
    assert x["std"] == pytest.approx(3.236694)
    assert (y["count"], y["mean"], y["median"], y["std"]) == (8, 3.875, 3.5, pytest.approx(2.748376))


def test_only_numeric_columns_are_described_one_row_each():
    result = describe_numeric(DATA)

    assert result["feature"].to_list() == ["x", "y"]
    assert result.columns == [
        "feature", "count", "missing_count", "missing_share", "n_unique", "mean", "std", "min", "p01", "p25",
        "median", "p75", "p99", "max", "zero_count", "negative_count", "top_1", "top_1_count", "top_1_share",
    ]


def test_shares_are_between_zero_and_one_not_percentages():
    x = row(describe_numeric(DATA), "x")

    assert x["missing_share"] == 1 / 8
    assert x["top_1_share"] == 2 / 7


def test_percentiles_interpolate_linearly():
    x = row(describe_numeric(DATA), "x")

    assert x["p25"] == 2.5 and x["p75"] == 7.0
    assert x["p01"] == pytest.approx(1.06) and x["p99"] == pytest.approx(9.82)


def test_n_unique_does_not_count_null_as_a_value():
    assert row(describe_numeric(DATA), "x")["n_unique"] == 6


def test_special_values_are_counted_and_left_out_of_every_statistic():
    data = pl.DataFrame({"a": [-999.0, 1.0, 2.0, 3.0, None, -999.0, float("nan"), -1.0, 0.0]})

    a = row(describe_numeric(data, special_values=[-999]), "a")

    assert a["special_m999_count"] == 2
    assert (a["count"], a["missing_count"]) == (5, 2)
    assert (a["min"], a["max"], a["mean"], a["zero_count"], a["negative_count"]) == (-1.0, 3.0, 1.0, 1, 1)
    assert a["missing_share"] == 2 / 9


def test_special_value_column_names_are_snake_case_safe():
    result = describe_numeric(pl.DataFrame({"a": [1.0]}), special_values=[-999, 0.5, 7])

    assert result.columns[-3:] == ["special_m999_count", "special_0_5_count", "special_7_count"]


def test_nan_is_missing_not_a_value():
    a = row(describe_numeric(pl.DataFrame({"a": [1.0, float("nan"), 3.0]})), "a")

    assert (a["count"], a["missing_count"], a["mean"]) == (2, 1, 2.0)


def test_top_value_ties_go_to_the_smallest_value():
    a = row(describe_numeric(pl.DataFrame({"a": [5, 2, 5, 2, 9]})), "a")

    assert (a["top_1"], a["top_1_count"], a["top_1_share"]) == (2.0, 2, 0.4)


def test_a_feature_of_only_missing_and_special_values_has_null_statistics():
    a = row(describe_numeric(pl.DataFrame({"a": [None, -999.0]}), special_values=[-999]), "a")

    assert a["count"] == 0 and a["mean"] is None and a["top_1"] is None and a["top_1_share"] is None


def test_without_numeric_columns_the_frame_is_empty_but_has_the_schema():
    empty = describe_numeric(DATA.select("name"), special_values=[-999])
    full = describe_numeric(DATA, special_values=[-999])

    assert empty.height == 0
    assert empty.schema == full.schema
    assert empty.columns[-1] == "special_m999_count"


def test_a_lazyframe_gives_a_lazyframe():
    result = describe_numeric(DATA.lazy(), special_values=[-999])

    assert isinstance(result, pl.LazyFrame)
    assert result.collect().equals(describe_numeric(DATA, special_values=[-999]))
    assert isinstance(describe_numeric(DATA.select("name").lazy()), pl.LazyFrame)


def test_pandas_in_pandas_out():
    result = describe_numeric(DATA.to_pandas(), special_values=[-999])

    assert isinstance(result, pd.DataFrame)
    assert result["feature"].tolist() == ["x", "y"]
    assert math.isclose(result.loc[0, "mean"], 34 / 7)


def test_inputs_are_not_mutated():
    before = DATA.clone()
    values = [-999, 0.5]

    describe_numeric(DATA, special_values=values)

    assert DATA.equals(before)
    assert values == [-999, 0.5]


def test_counts_keep_integers_beyond_two_to_the_53_apart():
    out = describe_numeric(pl.DataFrame({"ref": [2**53, 2**53 + 1, 2**53 + 1, 2**53 + 3]}))
    assert out.select("n_unique", "top_1_count").row(0) == (3, 2)
