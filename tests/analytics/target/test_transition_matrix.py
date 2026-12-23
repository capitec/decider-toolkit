import calendar
from datetime import date, datetime

import pandas as pd
import polars as pl
import pytest

from decikit.analytics import transition_matrix

MONTH_ENDS = [date(y, m, calendar.monthrange(y, m)[1]) for y in (2023, 2024, 2025) for m in range(1, 13)]


@pytest.mark.parametrize(("window", "months"), [("1q", "3mo"), ("1y", "12mo")])
def test_a_quarter_or_year_window_pairs_month_ends_as_its_months_do(window, months):
    data = pl.DataFrame({"account": [1] * len(MONTH_ENDS), "date": MONTH_ENDS, "arrears": [0] * len(MONTH_ENDS)})

    def counts(w):
        return transition_matrix(data["arrears"], data["account"], data["date"], [0, 30], w)

    assert counts(window).equals(counts(months))


JAN, FEB = date(2024, 1, 31), date(2024, 2, 29)


def _moves(rows, group=False, pandas=False):
    """The non-zero cells of the matrix as {(*group, from_band, to_band): count}."""
    data = pl.DataFrame(rows, schema=["account", "date", "arrears", *(["product"] if group else [])], orient="row")
    data = data.to_pandas() if pandas else data
    groups = [data["product"]] if group else None
    table = transition_matrix(data["arrears"], data["account"], data["date"], [0, 30, 60], "1mo", groups)
    if pandas:
        assert isinstance(table, pd.DataFrame)
        table = pl.from_pandas(table.astype({"from_band": str}))
    keys = ["product", "from_band"] if group else ["from_band"]
    cells = table.unpivot(index=keys, variable_name="to_band").filter(pl.col("value") > 0)
    return {row[:-1]: row[-1] for row in cells.rows()}


@pytest.mark.parametrize("pandas", [False, True])
def test_an_account_with_repeated_rows_on_a_date_is_counted_once(pandas):
    once = [(1, JAN, 45), (1, FEB, 45), (2, JAN, 0), (2, FEB, 0)]
    expected = {("31-60", "31-60"): 1, ("0", "0"): 1}
    assert _moves(once, pandas=pandas) == expected
    assert _moves(once[:2] * 3 + once[2:], pandas=pandas) == expected
    assert _moves([once[0]] * 3 + once[1:], pandas=pandas) == expected
    assert _moves([*once, once[1], once[1]], pandas=pandas) == expected


def test_the_last_of_the_tied_rows_of_a_date_is_used():
    assert _moves([(1, JAN, 0), (1, JAN, 45), (1, FEB, 100), (1, FEB, 10)]) == {("31-60", "1-30"): 1}


@pytest.mark.parametrize("pandas", [False, True])
def test_the_latest_time_of_a_date_is_used_in_any_row_order(pandas):
    rows = [
        (1, datetime(2024, 1, 31, 18), 45), (1, datetime(2024, 1, 31, 9), 0),
        (1, datetime(2024, 2, 29, 17), 100), (1, datetime(2024, 2, 29, 8), 10),
    ]
    assert _moves(rows, pandas=pandas) == {("31-60", "61+"): 1}
    assert _moves(rows[::-1], pandas=pandas) == {("31-60", "61+"): 1}


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_a_repeated_row_with_missing_arrears_does_not_hide_the_known_one(missing):
    assert _moves([(1, JAN, 45.0), (1, JAN, missing), (1, FEB, 0.0), (1, FEB, missing)]) == {("31-60", "0"): 1}
    assert _moves([(1, JAN, 45.0), (1, FEB, missing)]) == {}


def test_the_group_is_that_of_the_row_used():
    rows = [(1, JAN, 0, "card"), (1, JAN, 45, "loan"), (1, FEB, 0, "card"), (1, FEB, 0, "card")]
    assert _moves(rows, group=True) == {("loan", "31-60", "0"): 1}
