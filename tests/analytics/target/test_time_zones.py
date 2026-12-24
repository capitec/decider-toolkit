"""A zone-aware date counts as the day its own zone shows, as the same date without a zone does."""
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


def test_untyped_empty_dates_stay_missing():
    account, dates = pl.Series([1, 1]), pl.Series([None, None])
    assert cohort(account, dates).to_list() == [None, None]
    assert transition_matrix(pl.Series([0, 20]), account, dates, [0], "1mo")[["0", "1+"]].rows() == [(0, 0), (0, 0)]
