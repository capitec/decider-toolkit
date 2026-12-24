"""With a window in months, the last row on a month's latest date is the account's status for the month."""
import random
from datetime import date

import polars as pl
import pytest

from decikit.analytics import filter_month_end, target_default

JAN, FEB, MAR = date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31)
MID_JAN = date(2024, 1, 15)
in_each_definition = pytest.mark.parametrize("definition", ["ever", "point_in_time"])


def _labels(kind, days, flags, window, definition="ever"):
    data = pl.DataFrame({"account": [1] * len(days), "date": days, "default": flags})
    if kind == "lazy":
        expr = target_default(pl.col("default"), pl.col("account"), pl.col("date"), window, definition)
        return data.lazy().select(expr).collect().to_series().to_list()
    if kind == "pandas":
        data = data.to_pandas()
    labels = target_default(data["default"], data["account"], data["date"], window, definition)
    return pl.from_pandas(labels).to_list() if kind == "pandas" else labels.to_list()


@pytest.mark.parametrize("kind", ["lazy", "polars", "pandas"])
@in_each_definition
@pytest.mark.parametrize(
    ("days", "flags", "expected"),
    [
        pytest.param([JAN, JAN, FEB], [1, 0, 1], [1, 1, None], id="default corrected away at t"),
        pytest.param([JAN, JAN, FEB], [0, 1, 1], [None, None, None], id="default added at t"),
        pytest.param([JAN, FEB, FEB], [0, 1, 0], [0, None, None], id="default corrected away in the window"),
        pytest.param([JAN, FEB, FEB], [0, 0, 1], [1, None, None], id="default added in the window"),
        pytest.param([FEB, JAN, MID_JAN, JAN], [1, 1, 1, 0], [None, 1, 1, 1], id="dates out of order"),
        pytest.param([JAN, JAN, FEB], [0, None, 1], [None, None, None], id="status withdrawn at t"),
    ],
)
def test_the_last_of_the_rows_on_a_months_latest_date_counts(kind, definition, days, flags, expected):
    assert _labels(kind, days, flags, "1mo", definition) == expected


@in_each_definition
def test_labels_are_those_of_the_frame_reduced_to_month_ends(definition):
    # About 30 rows per account and date, so an unstable sort of the ties would show.
    draw = random.Random(0)
    data = pl.DataFrame({
        "row": range(3000),
        "account": [draw.randrange(25) for _ in range(3000)],
        "date": [draw.choice([MID_JAN, JAN, FEB, MAR]) for _ in range(3000)],
        "default": [draw.randrange(2) for _ in range(3000)],
    })
    label = target_default(pl.col("default"), pl.col("account"), pl.col("date"), "1mo", definition).alias("label")
    month_ends = filter_month_end(data, "date", "account").with_columns(label)
    assert set(month_ends["label"]) == {0, 1, None}
    of_all_rows = dict(data.with_columns(label).select("row", "label").iter_rows())
    assert [of_all_rows[row] for row in month_ends["row"]] == month_ends["label"].to_list()
