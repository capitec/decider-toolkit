import polars as pl

from decikit._tooling.mcp._tools import _tally


def test_tally_of_a_column_named_count():
    assert sorted(_tally(pl.Series("count", [1, 2, 2])), key=lambda r: r["value"]) == [
        {"value": 1, "count": 1}, {"value": 2, "count": 2}]


def test_a_high_cardinality_column_is_summarised_not_listed():
    assert _tally(pl.Series("score", [0.5 * i for i in range(500)])) == [
        {"distinct": 500, "count": 500, "min": 0.0, "max": 249.5}]


def test_a_few_distinct_values_are_listed_with_their_counts():
    tally = _tally(pl.Series("band", ["a", "b", "a"] * 7 + [str(i) for i in range(17)]))
    assert len(tally) == 19 and {"value": "a", "count": 14} in tally


def test_a_high_cardinality_column_without_an_order_has_no_range():
    assert _tally(pl.Series("s", [{"a": i} for i in range(40)])) == [{"distinct": 40, "count": 40}]
