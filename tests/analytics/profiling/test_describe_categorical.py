import pandas as pd
import polars as pl

from decikit.analytics.profiling import describe_categorical

DATA = pl.DataFrame({
    "color": ["red", "blue", "red", "green", None, "blue", "red"],
    "n": [1, 2, 3, 4, 5, 6, 7],
})


def row(frame: pl.DataFrame, feature: str) -> dict:
    return frame.filter(pl.col("feature") == feature).to_dicts()[0]


def test_counts_levels_and_top_three_with_shares_of_the_non_missing_count():
    color = row(describe_categorical(DATA), "color")

    assert (color["count"], color["missing_count"], color["n_unique"]) == (6, 1, 3)
    assert color["missing_share"] == 1 / 7
    assert (color["top_1"], color["top_1_count"], color["top_1_share"]) == ("red", 3, 0.5)
    assert (color["top_2"], color["top_2_count"], color["top_2_share"]) == ("blue", 2, 2 / 6)
    assert (color["top_3"], color["top_3_count"], color["min_level_share"]) == ("green", 1, 1 / 6)


def test_matches_credit_crate_mode_and_counts():
    # Reference: describe_categorical on ["a","b","b","c","c","d",None] gave count 6, mode "b" (2).
    frame = pl.DataFrame({"c": ["a", "b", "b", "c", "c", "d", None]})

    c = row(describe_categorical(frame), "c")

    assert (c["count"], c["top_1"], c["top_1_count"]) == (6, "b", 2)


def test_only_categorical_dtypes_are_described():
    assert describe_categorical(DATA)["feature"].to_list() == ["color"]


def test_null_is_not_a_level():
    # cc counted the null in cardinality (5 here).
    frame = pl.DataFrame({"c": ["a", "b", "b", "c", "c", "d", None]})

    assert row(describe_categorical(frame), "c")["n_unique"] == 4


def test_fewer_than_three_levels_leave_the_rest_null():
    frame = pl.DataFrame({"g": ["m", "m", "m", "f", "f"]})

    g = row(describe_categorical(frame), "g")

    assert g["top_2"] == "f" and g["top_3"] is None
    assert g["top_3_count"] is None and g["top_3_share"] is None
    assert g["min_level_share"] == 0.4


def test_ties_are_ordered_by_count_then_level_and_the_second_level_is_kept():
    # cc dropped the 2nd mode when it tied the 3rd.
    frame = pl.DataFrame({"c": ["z", "z", "z", "b", "b", "a", "a"]})

    c = row(describe_categorical(frame), "c")

    assert (c["top_1"], c["top_2"], c["top_3"]) == ("z", "a", "b")


def test_string_categorical_enum_and_boolean_are_all_described():
    frame = pl.DataFrame({
        "s": ["a", "b", "a"],
        "cat": pl.Series(["x", "y", "x"], dtype=pl.Categorical),
        "enum": pl.Series(["p", "q", "p"], dtype=pl.Enum(["p", "q", "r"])),
        "flag": [True, False, True],
    })

    result = describe_categorical(frame)

    assert result["feature"].to_list() == ["s", "cat", "enum", "flag"]
    assert result["top_1"].to_list() == ["a", "x", "p", "true"]
    assert result.schema["top_1"] == pl.String
    assert row(result, "enum")["n_unique"] == 2


def test_without_categorical_columns_the_frame_is_empty_but_has_the_schema():
    empty = describe_categorical(DATA.select("n"))

    assert empty.height == 0
    assert empty.schema == describe_categorical(DATA).schema


def test_a_lazyframe_gives_a_lazyframe():
    result = describe_categorical(DATA.lazy())

    assert isinstance(result, pl.LazyFrame)
    assert result.collect().equals(describe_categorical(DATA))
    assert isinstance(describe_categorical(DATA.select("n").lazy()), pl.LazyFrame)


def test_pandas_in_pandas_out():
    result = describe_categorical(DATA.to_pandas())

    assert isinstance(result, pd.DataFrame)
    assert result.loc[0, "top_1"] == "red"


def test_inputs_are_not_mutated():
    before = DATA.clone()

    describe_categorical(DATA)

    assert DATA.equals(before)
