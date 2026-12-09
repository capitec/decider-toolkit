import polars as pl

from decikit._tooling.mcp._tools import _tally


def test_tally_of_a_column_named_count():
    assert sorted(_tally(pl.Series("count", [1, 2, 2])), key=lambda r: r["value"]) == [
        {"value": 1, "count": 1}, {"value": 2, "count": 2}]
