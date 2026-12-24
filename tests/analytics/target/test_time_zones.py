"""A zone-aware date counts as the day its own zone shows; a date column that holds no dates gives missing values."""
from datetime import date, datetime

import polars as pl
import pytest

from decikit.analytics.target import cohort, target_default, transition_matrix

# Midnight east of Greenwich is the day before in UTC; 22:00 west of it is the day after.
CLOCKS = [(None, 0), ("UTC", 0), ("Africa/Johannesburg", 0), ("Pacific/Auckland", 0), ("America/New_York", 22)]
in_each_zone = pytest.mark.parametrize("zone, hour", CLOCKS)
in_each_frame = pytest.mark.parametrize("pandas", [False, True])


def _frame(days, zone, hour, pandas, **columns):
    dates = pl.Series([datetime(2024, month, day, hour) for month, day in days]).dt.replace_time_zone(zone)
    data = pl.DataFrame({"account": [1] * len(days), "date": dates, **columns})
    return data.to_pandas() if pandas else data


def _values(series, pandas):
    return pl.from_pandas(series).to_list() if pandas else series.to_list()


@in_each_zone
@in_each_frame
@pytest.mark.parametrize("window", ["1mo", "30d"])
def test_transition_matrix_pairs_local_dates(zone, hour, pandas, window):
    days = [(1, 31), (2, 29), (3, 31)] if window == "1mo" else [(1, 31), (3, 1), (3, 31)]
    data = _frame(days, zone, hour, pandas, arrears=[0, 20, 40])
    table = transition_matrix(data["arrears"], data["account"], data["date"], [0, 30], window)
    assert table[["0", "1-30", "31+"]].to_numpy().tolist() == [[0, 1, 0], [0, 0, 1], [0, 0, 0]]


@in_each_zone
@in_each_frame
def test_cohort_is_the_local_month(zone, hour, pandas):
    data = _frame([(2, 1), (2, 29)], zone, hour, pandas)
    first_seen = cohort(data["account"], data["date"])
    opened = cohort(data["account"], data["date"], data["date"])
    expected = [datetime(2024, 2, 1)] * 2 if pandas else [date(2024, 2, 1)] * 2
    assert _values(first_seen, pandas) == _values(opened, pandas) == expected


@in_each_zone
@in_each_frame
def test_target_default_collapses_local_months(zone, hour, pandas):
    days = [(1, 31), (2, 1), (2, 29), (3, 1), (3, 31)]
    data = _frame(days, zone, hour, pandas, default=[0, 1, 0, 0, 1])
    for definition in ("ever", "point_in_time"):
        labels = target_default(data["default"], data["account"], data["date"], "1mo", definition)
        assert _values(labels, pandas) == [0, 1, 1, None, None]


@in_each_zone
def test_target_default_counts_local_days_over_a_clock_change(zone, hour):
    data = _frame([(3, 1), (3, 31), (4, 30)], zone, hour, False, default=[0, 0, 1])
    for definition in ("ever", "point_in_time"):
        labels = target_default(data["default"], data["account"], data["date"], "30d", definition)
        assert labels.to_list() == [0, 1, None]


@in_each_zone
def test_expressions_use_the_local_date_in_a_lazy_frame(zone, hour):
    data = _frame([(1, 31), (2, 1), (2, 29)], zone, hour, False, default=[0, 1, 1]).lazy()
    account, day = pl.col("account"), pl.col("date")
    out = data.select(cohort(account, day, day), target_default(pl.col("default"), account, day, "1mo")).collect()
    assert out["cohort"].to_list() == [date(2024, 1, 1), date(2024, 2, 1), date(2024, 2, 1)]
    assert out["target_default"].to_list() == [1, None, None]


# The types a date column can have when it holds no date, for example an empty column of a CSV file.
in_each_empty_type = pytest.mark.parametrize("dtype, pandas", [
    (pl.Null, False), (pl.String, False), (pl.Int64, False), (pl.Float64, False),
    (object, True), (float, True), ("str", True),
])


def _no_dates(rows, dtype, pandas):
    if pandas:
        import pandas as pd
        return pd.DataFrame({"account": [1] * rows, "flag": [0, 1][:rows], "date": pd.Series([None] * rows, dtype=dtype)})
    return pl.DataFrame({"account": [1] * rows, "flag": [0, 1][:rows], "date": pl.Series([None] * rows, dtype=dtype)})


@in_each_empty_type
def test_a_date_column_without_dates_gives_missing_values(dtype, pandas):
    data = _no_dates(2, dtype, pandas)
    seen = _frame([(1, 31), (2, 29)], None, 0, pandas)["date"]
    assert _values(cohort(data["account"], data["date"]), pandas) == [None, None]
    assert _values(cohort(data["account"], seen, data["date"]), pandas) == [None, None]
    table = transition_matrix(data["flag"], data["account"], data["date"], [0], "1mo")
    assert table[["0", "1+"]].to_numpy().tolist() == [[0, 0], [0, 0]]


@in_each_empty_type
def test_a_frame_without_rows_gives_an_empty_result(dtype, pandas):
    data = _no_dates(0, dtype, pandas)
    assert len(cohort(data["account"], data["date"])) == 0
    assert len(cohort(data["account"], data["date"], data["date"])) == 0
    assert len(target_default(data["flag"], data["account"], data["date"], "1mo")) == 0
    table = transition_matrix(data["flag"], data["account"], data["date"], [0], "1mo")
    assert table[["0", "1+"]].to_numpy().tolist() == [[0, 0], [0, 0]]


@pytest.mark.parametrize("dtype", [pl.Null, pl.String, pl.Int64])
def test_an_open_date_column_without_dates_works_in_a_lazy_frame(dtype):
    data = pl.LazyFrame({"account": [1, 2], "date": [date(2024, 1, 31)] * 2, "open": pl.Series([None] * 2, dtype=dtype)})
    out = data.select(cohort(pl.col("account"), pl.col("date"), pl.col("open")))
    assert out.collect_schema() == {"cohort": pl.Date}
    assert out.collect()["cohort"].to_list() == [None, None]
