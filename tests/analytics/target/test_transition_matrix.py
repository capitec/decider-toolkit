import calendar
from datetime import date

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
