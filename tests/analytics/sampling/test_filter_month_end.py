from datetime import date, datetime

import pandas as pd
import polars as pl

from decikit.analytics.sampling import filter_month_end

DATA = pl.DataFrame({
    "account": ["a", "a", "a", "b", "b", "a", "c"],
    "observation_date": [date(2024, 1, 15), date(2024, 1, 31), date(2024, 2, 10), date(2024, 1, 5),
                         date(2024, 1, 5), date(2024, 1, 20), None],
    "balance": [10, 20, 30, 40, 50, 60, 70],
})


def test_keeps_the_latest_date_of_each_account_and_month_in_input_order():
    result = filter_month_end(DATA, "observation_date", "account")

    assert result["balance"].to_list() == [20, 30, 50]
    assert result.columns == DATA.columns


def test_a_tie_on_the_latest_date_keeps_only_the_last_row():
    result = filter_month_end(DATA, "observation_date", "account")

    assert result.filter(pl.col("account") == "b")["balance"].to_list() == [50]
    assert result.group_by("account", pl.col("observation_date").dt.month()).len()["len"].max() == 1


def test_rows_with_a_null_date_are_dropped():
    assert "c" not in filter_month_end(DATA, "observation_date", "account")["account"].to_list()


def test_same_month_of_different_years_is_kept_separately():
    data = pl.DataFrame({"account": ["a", "a"], "d": [date(2023, 1, 31), date(2024, 1, 31)]})

    assert filter_month_end(data, "d", "account").height == 2


def test_datetime_dates_work():
    data = pl.DataFrame({"account": ["a", "a"], "d": [datetime(2024, 1, 1, 23), datetime(2024, 1, 2, 1)]})

    assert filter_month_end(data, "d", "account")["d"].to_list() == [datetime(2024, 1, 2, 1)]


def test_a_lazyframe_gives_a_lazyframe():
    result = filter_month_end(DATA.lazy(), "observation_date", "account")

    assert isinstance(result, pl.LazyFrame)
    assert result.collect().equals(filter_month_end(DATA, "observation_date", "account"))


def test_pandas_keeps_the_index_of_the_kept_rows():
    data = DATA.to_pandas().set_index(pd.Index([10, 11, 12, 13, 14, 15, 16]))

    result = filter_month_end(data, "observation_date", "account")

    assert isinstance(result, pd.DataFrame)
    assert result.index.tolist() == [11, 12, 14]
    assert result["balance"].tolist() == [20, 30, 50]


def test_inputs_are_not_mutated():
    before = DATA.clone()
    pdata = DATA.to_pandas()
    pbefore = pdata.copy()

    filter_month_end(DATA, "observation_date", "account")
    filter_month_end(pdata, "observation_date", "account")

    assert DATA.equals(before)
    assert pdata.equals(pbefore)
