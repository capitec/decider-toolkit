"""`correlation_clusters`: connected components of the features linked by absolute correlation."""
import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from decikit.analytics.selection import correlation_clusters


@pytest.fixture
def features() -> pl.DataFrame:
    """`a`, `b`, `d` move together (`d` against), `e`, `g` move together, `c` and `f` are alone."""
    rng = np.random.default_rng(1)
    n = 300
    a = rng.normal(size=n)
    frame = pl.DataFrame({
        "a": a,
        "b": 0.9 * a + 0.3 * rng.normal(size=n),
        "c": rng.normal(size=n),
        "d": -a + 0.5 * rng.normal(size=n),
        "e": rng.normal(size=n),
        "f": rng.normal(size=n),
    })
    return frame.with_columns(g=pl.col("e") * 2 + 0.2 * pl.col("f"))


def _rows(result) -> list[tuple]:
    return list(result.iter_rows())


def test_clusters_agree_with_credit_crate(features):
    # Credit Crate corr_cluster on this data.
    assert _rows(correlation_clusters(features, 0.5)) == [("a", 1), ("b", 1), ("d", 1), ("e", 2), ("g", 2)]
    assert _rows(correlation_clusters(features, 0.7)) == [("a", 1), ("b", 1), ("d", 1), ("e", 2), ("g", 2)]
    assert _rows(correlation_clusters(features, 0.9)) == [("a", 1), ("b", 1), ("e", 2), ("g", 2)]


def test_the_documented_example_clusters_pairs_and_omits_the_singleton():
    df = pl.DataFrame({
        "income": [100.0, 200, 300, 400, 500],
        "salary": [101.0, 199, 305, 402, 498],
        "age": [45.0, 32, 58, 25, 60],
        "tenure": [46.0, 31, 59, 24, 61],
        "region": [1.0, 4, 2, 5, 3],
    })

    result = correlation_clusters(df)

    assert result.schema == pl.Schema({"feature": pl.String, "cluster": pl.Int64})
    assert _rows(result) == [("income", 1), ("salary", 1), ("age", 2), ("tenure", 2)]


def test_a_negative_correlation_links_as_a_positive_one_does(features):
    assert correlation_clusters(features, 0.85).filter(feature="d")["cluster"].to_list() == [1]


def test_linking_is_transitive():
    n = 400
    rng = np.random.default_rng(3)
    a = rng.normal(size=n)
    b = a + 0.7 * rng.normal(size=n)
    c = b + 0.7 * rng.normal(size=n)
    df = pl.DataFrame({"a": a, "b": b, "c": c})
    corr = np.corrcoef([a, b, c])
    assert abs(corr[0, 2]) < 0.8 < min(abs(corr[0, 1]), abs(corr[1, 2]))

    assert _rows(correlation_clusters(df, 0.8)) == [("a", 1), ("b", 1), ("c", 1)]


def test_a_pair_exactly_at_the_threshold_is_linked():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]})

    assert _rows(correlation_clusters(df, 1.0)) == [("x", 1), ("y", 1)]


def test_clusters_are_numbered_by_their_first_feature_in_column_order(features):
    reordered = features.select("e", "a", "g", "c", "b", "d", "f")

    assert _rows(correlation_clusters(reordered)) == [("e", 1), ("g", 1), ("a", 2), ("b", 2), ("d", 2)]


def test_uncorrelated_features_give_an_empty_report(features):
    result = correlation_clusters(features.select("c", "f"))

    assert result.is_empty()
    assert result.schema == pl.Schema({"feature": pl.String, "cluster": pl.Int64})


def test_a_constant_feature_joins_no_cluster():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0], "k": [5.0, 5.0, 5.0, 5.0]})

    assert _rows(correlation_clusters(df)) == [("x", 1), ("y", 1)]


def test_integer_features_are_numeric():
    df = pl.DataFrame({"x": [1, 2, 3, 4], "y": [3, 5, 7, 9]})

    assert _rows(correlation_clusters(df)) == [("x", 1), ("y", 1)]


def test_a_non_numeric_feature_raises():
    df = pl.DataFrame({"x": [1.0, 2.0], "channel": ["web", "app"]})

    with pytest.raises(ValueError, match="'channel' is String, not numeric"):
        correlation_clusters(df)


def test_an_unknown_method_raises(features):
    with pytest.raises(ValueError, match="method must be 'pearson' or 'spearman'"):
        correlation_clusters(features, method="kendall")


def test_spearman_links_a_monotonic_relationship_that_pearson_misses():
    x = np.linspace(0, 10, 200)
    df = pl.DataFrame({"x": x, "y": np.exp(x), "z": np.cos(x * 7)})

    assert correlation_clusters(df, 0.95, method="pearson").is_empty()
    assert _rows(correlation_clusters(df, 0.95, method="spearman")) == [("x", 1), ("y", 1)]


def test_spearman_ranks_ties_by_their_average():
    # Pearson on average ranks: x ranks 1, 2.5, 2.5, 4 against y ranks 1, 2, 3, 4.
    df = pl.DataFrame({"x": [1.0, 2.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0, 4.0]})
    expected = np.corrcoef([1.0, 2.5, 2.5, 4.0], [1.0, 2.0, 3.0, 4.0])[0, 1]

    assert _rows(correlation_clusters(df, expected - 1e-9, method="spearman")) == [("x", 1), ("y", 1)]
    assert correlation_clusters(df, expected + 1e-9, method="spearman").is_empty()


def test_rows_with_a_missing_value_are_dropped_before_correlating():
    clean = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]})
    dirty = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, None, 7.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0, 1.0, float("nan")]})

    assert_frame_equal(correlation_clusters(dirty), correlation_clusters(clean))


def test_a_weight_of_one_equals_no_weight(features):
    weighted = features.with_columns(w=pl.lit(1.0))

    assert_frame_equal(correlation_clusters(weighted, 0.85, weight="w"), correlation_clusters(features, 0.85))


def test_a_weight_of_two_equals_the_row_twice(features):
    head = features.head(60)
    repeats = pl.Series([2 if i % 3 == 0 else 1 for i in range(60)])
    weighted = head.with_columns(w=repeats)
    duplicated = head.with_columns(w=repeats).select(pl.all().repeat_by("w").explode()).drop("w")
    for threshold in (0.3, 0.5, 0.8, 0.9):
        assert_frame_equal(correlation_clusters(weighted, threshold, weight="w"),
                           correlation_clusters(duplicated, threshold))


def test_weights_change_the_correlation():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [1.0, 2.0, 3.0, 4.0, 5.0, 0.0]
    df = pl.DataFrame({"x": x, "y": y, "w": [1.0, 1.0, 1.0, 1.0, 1.0, 0.001]})
    plain = abs(np.corrcoef(x, y)[0, 1])

    assert correlation_clusters(df.drop("w"), plain + 1e-6).is_empty()
    assert _rows(correlation_clusters(df, 0.9, weight="w")) == [("x", 1), ("y", 1)]
    assert correlation_clusters(df.drop("w"), 0.9).is_empty()


def test_the_weight_column_is_not_a_feature(features):
    weighted = features.with_columns(w=pl.Series(np.arange(300) % 3 + 1.0))

    assert "w" not in correlation_clusters(weighted, 0.0, weight="w")["feature"].to_list()


def test_an_unnamed_pandas_weight_hides_no_feature(features):
    renamed = features.rename({"a": "weight"}).to_pandas()

    result = correlation_clusters(renamed, weight=pd.Series(np.ones(300)))

    assert result["feature"].tolist() == ["weight", "b", "d", "e", "g"]


def test_a_weight_series_needs_one_value_per_row(features):
    with pytest.raises(ValueError, match="weight has 2 values"):
        correlation_clusters(features, weight=pl.Series("w", [1.0, 2.0]))


def test_scores_mark_the_best_member_of_each_cluster(features):
    scores = {"a": 0.1, "b": 0.5, "d": 0.2, "e": 0.9, "g": 0.3, "c": 5.0}

    result = correlation_clusters(features, scores=scores)

    assert result.columns == ["feature", "cluster", "is_best"]
    assert result.schema["is_best"] == pl.Boolean
    assert _rows(result) == [("a", 1, False), ("b", 1, True), ("d", 1, False), ("e", 2, True), ("g", 2, False)]


def test_a_tie_in_scores_goes_to_the_first_column(features):
    result = correlation_clusters(features, scores={"a": 1.0, "b": 1.0, "d": 1.0, "e": 0.0, "g": 0.0})

    assert result.filter("is_best")["feature"].to_list() == ["a", "e"]


def test_features_without_a_score_rank_last(features):
    result = correlation_clusters(features, scores={"d": -3.0, "g": float("nan")})

    assert result.filter("is_best")["feature"].to_list() == ["d", "e"]


def test_lazy_polars_and_pandas_agree_and_return_a_table(features):
    expected = correlation_clusters(features, scores={"a": 1.0})

    lazy = correlation_clusters(features.lazy(), scores={"a": 1.0})
    pandas = correlation_clusters(features.to_pandas(), scores={"a": 1.0})

    assert isinstance(lazy, pl.DataFrame)
    assert_frame_equal(lazy, expected)
    assert isinstance(pandas, pd.DataFrame)
    assert_frame_equal(pl.from_pandas(pandas), expected)


def test_inputs_are_not_mutated(features):
    before = features.clone()
    pandas = features.to_pandas()
    pandas_before = pandas.copy()
    scores = {"a": 1.0}

    correlation_clusters(features, scores=scores)
    correlation_clusters(pandas, method="spearman")

    assert_frame_equal(features, before)
    pd.testing.assert_frame_equal(pandas, pandas_before)
    assert scores == {"a": 1.0}
