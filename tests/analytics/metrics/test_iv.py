"""`iv` is the sum of the bin table's IV."""
from pathlib import Path

import polars as pl
import pytest

from decikit.analytics.binning import bin_table
from decikit.analytics.metrics import iv

DATA = pl.read_csv(Path(__file__).parents[1] / "resources" / "iv_table_test_data.csv")


def test_iv_is_the_sum_of_the_bin_tables_iv():
    # Credit Crate: iv_table(df["age"], df["default"], [29, 38, 48])["iv"].sum()
    assert iv(DATA["age"], DATA["default"], [29, 38, 48]) == pytest.approx(1.089643 + 0.618448 + 0.032139, abs=1e-5)
    assert iv(DATA["age"], DATA["default"], [29, 38, 48]) == bin_table(DATA["age"], DATA["default"], [29, 38, 48])["iv"].sum()


def test_pandas_and_weight():
    assert iv(DATA["age"].to_pandas(), DATA["default"].to_pandas(), [29]) == pytest.approx(iv(DATA["age"], DATA["default"], [29]))
    assert iv(DATA["age"], DATA["default"], [29], pl.Series([1.0] * len(DATA))) == pytest.approx(
        iv(DATA["age"], DATA["default"], [29]))
