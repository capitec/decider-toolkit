import calendar
import math
import random
from datetime import date, datetime, timedelta

import pandas as pd
import polars as pl
import pytest

from decikit.analytics.featurisation import Ratio, WindowFeature, ratio_pairs, window_features

MONTHS = [date(2024, m, 1) for m in (1, 2, 3, 4, 5)]


@pytest.fixture
def data() -> pl.DataFrame:
    return pl.DataFrame({
        "account": ["a"] * 5 + ["b"] * 4,
        "date": MONTHS + MONTHS[:4],
        "x": [1.0, 2, 3, 4, 5, 10, 20, 30, 40],
        "y": [2.0, 4, 8, 16, 32, 5, 5, 5, 5],
    })


def run(data, features, account="account"):
    return window_features(data, features, "date", account)


def test_credit_crate_parity_ratio_values(data):
    # Reference numbers from credit_crate ratio_features (sorted by date there; per account here).
    ratio = Ratio(WindowFeature("x", "sum", "1mo"), WindowFeature("x", "sum", "2mo"))
    out = run(data, [ratio])
    values = out[ratio.name].to_list()
    assert values[:2] == [None, None]
    assert values[2:5] == pytest.approx([0.6, 4 / 7, 5 / 9])
    assert values[5:7] == [None, None]
    assert values[7:] == pytest.approx([0.6, 4 / 7])


def test_credit_crate_parity_one_month_ratios(data):
    same = Ratio(WindowFeature("x", "sum", "1mo"), WindowFeature("x", "last", "1mo"))
    out = run(data, [same])
    assert out[same.name].to_list() == [None, 1.0, 1.0, 1.0, 1.0, None, 1.0, 1.0, 1.0]


def test_window_is_half_open_on_the_left(data):
    out = run(data, [WindowFeature("x", "sum", "2mo")])
    # row 4 of account a (April): (Feb, Apr] = Mar + Apr
    assert out["x_sum_2mo"].to_list() == [None, None, 5.0, 7.0, 9.0, None, None, 50.0, 70.0]


def test_a_month_window_on_month_end_snapshots_holds_whole_months():
    d = pl.DataFrame({
        "date": [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31), date(2024, 4, 30)],
        "x": [1.0, 10.0, 100.0, 1000.0],
    })
    out = window_features(d, [WindowFeature("x", "sum", "1mo"), WindowFeature("x", "sum", "3mo")], "date")
    # 30 Apr less a month is 31 Mar, not 30 Mar; less three months is 31 Jan, the first observation.
    assert out["x_sum_1mo"].to_list() == [None, 10.0, 100.0, 1000.0]
    assert out["x_sum_3mo"].to_list() == [None, None, None, 1110.0]


def test_a_month_window_from_a_mid_month_date_is_the_plain_offset():
    d = pl.DataFrame({"date": [date(2024, 2, 29), date(2024, 3, 30)], "x": [1.0, 2.0]})
    out = window_features(d, [WindowFeature("x", "sum", "1mo")], "date")
    assert out["x_sum_1mo"].to_list() == [None, 2.0]


def test_all_history_is_cumulative_and_always_covered(data):
    out = run(data, [WindowFeature("x", "sum"), WindowFeature("x", "max"), WindowFeature("x", "first")])
    assert out["x_sum_all"].to_list() == [1.0, 3.0, 6.0, 10.0, 15.0, 10.0, 30.0, 60.0, 100.0]
    assert out["x_max_all"].to_list() == [1.0, 2, 3, 4, 5, 10, 20, 30, 40]
    assert out["x_first_all"].to_list() == [1.0] * 5 + [10.0] * 4


@pytest.mark.parametrize(("operation", "expected"), [
    ("sum", 9.0), ("mean", 4.5), ("max", 5.0), ("min", 4.0), ("first", 4.0), ("last", 5.0),
])
def test_operations_over_two_months(data, operation, expected):
    out = run(data, [WindowFeature("x", operation, "2mo")])
    assert out[f"x_{operation}_2mo"][4] == expected


def test_history_check_is_per_account():
    # cc compared with the earliest date of the whole frame, so b's first months were wrongly filled.
    d = pl.DataFrame({
        "account": ["a", "a", "a", "b", "b", "b"],
        "date": [date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)] * 2,
        "x": [1.0] * 6,
    })
    d = d.with_columns(date=pl.when(pl.col("account") == "b").then(pl.col("date").dt.offset_by("2mo")).otherwise(pl.col("date")))
    out = window_features(d, [WindowFeature("x", "sum", "2mo")], "date", "account")
    assert out["x_sum_2mo"].to_list() == [None, None, 2.0, None, None, 2.0]


def test_without_account_windows_roll_across_the_frame():
    d = pl.DataFrame({"date": MONTHS, "x": [1.0, 2, 3, 4, 5]})
    out = window_features(d, [WindowFeature("x", "sum", "2mo")], "date")
    assert out["x_sum_2mo"].to_list() == [None, None, 5.0, 7.0, 9.0]


def test_zero_denominator_gives_null_not_inf():
    d = pl.DataFrame({"date": MONTHS, "x": [1.0, 2, 3, 4, 5], "z": [0.0, 0, 1, 0, 2]})
    ratio = Ratio(WindowFeature("x", "last", "1mo"), WindowFeature("z", "last", "1mo"))
    out = window_features(d, [ratio], "date")
    assert out[ratio.name].to_list() == [None, None, 3.0, None, 2.5]


def test_null_denominator_gives_null():
    d = pl.DataFrame({"date": MONTHS, "x": [1.0] * 5, "z": [None, 1.0, None, 2.0, 4.0]})
    ratio = Ratio(WindowFeature("x", "last", "1mo"), WindowFeature("z", "last", "1mo"))
    assert window_features(d, [ratio], "date")[ratio.name].to_list() == [None, 1.0, None, 0.5, 0.25]


@pytest.mark.parametrize("operation", ["sum", "mean", "max", "min", "first", "last"])
@pytest.mark.parametrize(("x_type", "y_type"), [
    (pl.Decimal(18, 2), pl.Decimal(18, 2)),
    (pl.Decimal(18, 2), pl.Int64),
    (pl.Int64, pl.Decimal(38, 0)),
])
def test_a_ratio_over_decimals_is_not_rounded_to_their_scale(operation, x_type, y_type):
    d = pl.DataFrame({"date": MONTHS, "x": [1, 2, 2, 5, 1], "y": [3, 3, 300, 2000, 3]})
    ratio = Ratio(WindowFeature("x", operation, "1mo"), WindowFeature("y", operation, "1mo"))
    out = window_features(d.cast({"x": x_type, "y": y_type}), [ratio], "date")[ratio.name]
    assert out.dtype == pl.Float64
    assert out.to_list() == [None, *(pytest.approx(v) for v in (2 / 3, 2 / 300, 5 / 2000, 1 / 3))]


@pytest.mark.parametrize("x_type", [pl.Decimal(18, 2), pl.Int64])
def test_a_zero_decimal_denominator_gives_null(x_type):
    # Polars raises for a Decimal zero divisor in 60 rows, but not in 10.
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(60)]
    d = pl.DataFrame({"date": dates, "x": [1] * 60, "z": [0, 4, 4] * 20}).cast({"x": x_type, "z": pl.Decimal(18, 2)})
    ratio = Ratio(WindowFeature("x", "sum", "1d"), WindowFeature("z", "sum", "1d"))
    assert window_features(d, [ratio], "date")[ratio.name].to_list() == [None, 0.25, 0.25] * 20


def test_a_plain_feature_over_decimals_stays_decimal():
    d = pl.DataFrame({"date": MONTHS, "x": [1, 2, 3, 4, 5]}, schema_overrides={"x": pl.Decimal(18, 2)})
    out = window_features(d, [WindowFeature("x", "sum", "2mo")], "date")["x_sum_2mo"]
    assert out.dtype.is_decimal()
    assert out.to_list() == [None, None, 5, 7, 9]


def test_input_row_order_is_kept(data):
    shuffled = data.sample(fraction=1.0, shuffle=True, seed=3)
    out = run(shuffled, [WindowFeature("x", "sum", "2mo")])
    assert out.select("account", "date", "x").equals(shuffled.select("account", "date", "x"))
    expected = run(data, [WindowFeature("x", "sum", "2mo")]).join(shuffled.select("account", "date"), on=["account", "date"], how="semi")
    assert out.sort("account", "date").equals(expected.sort("account", "date"))


def test_ratio_adds_only_the_ratio_column(data):
    ratio = Ratio(WindowFeature("x", "last", "1mo"), WindowFeature("y", "mean", "2mo"))
    out = run(data, [ratio, WindowFeature("x", "max", "2mo")])
    assert out.columns == [*data.columns, ratio.name, "x_max_2mo"]


def test_ratio_pairs_feed_window_features(data):
    pairs = ratio_pairs(["x"], operations=["sum"], windows=["1mo", "2mo"])
    out = run(data, pairs)
    assert out.columns[-2:] == [p.name for p in pairs]


def test_lazyframe_in_lazyframe_out(data):
    out = run(data.lazy(), [WindowFeature("x", "sum", "2mo")])
    assert isinstance(out, pl.LazyFrame)
    assert out.collect()["x_sum_2mo"][2] == 5.0


def test_dataframe_in_dataframe_out(data):
    assert isinstance(run(data, [WindowFeature("x", "sum", "2mo")]), pl.DataFrame)


def test_pandas_keeps_index_and_order(data):
    frame = data.to_pandas()
    frame.index = pd.Index(range(100, 109), name="row")
    out = run(frame, [WindowFeature("x", "sum", "2mo")])
    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(frame.index)
    assert out["x_sum_2mo"].tolist()[2:5] == [5.0, 7.0, 9.0]
    assert out["x_sum_2mo"].isna().tolist()[:2] == [True, True]


def test_inputs_not_mutated(data):
    before = data.clone()
    features = [WindowFeature("x", "sum", "2mo")]
    run(data, features)
    assert data.equals(before)
    assert features == [WindowFeature("x", "sum", "2mo")]


@pytest.mark.parametrize(("window", "months"), [("1q", "3mo"), ("1y", "12mo")])
def test_a_quarter_or_year_window_on_month_ends_matches_its_months(window, months):
    ends = [date(y, m, calendar.monthrange(y, m)[1]) for y in (2023, 2024, 2025) for m in range(1, 13)]
    d = pl.DataFrame({"date": ends, "x": [2.0 ** i for i in range(len(ends))]})
    out = window_features(d, [WindowFeature("x", "sum", window), WindowFeature("x", "sum", months)], "date")
    assert out[f"x_sum_{window}"].to_list() == out[f"x_sum_{months}"].to_list()


@pytest.mark.parametrize("account", ["account", None])
@pytest.mark.parametrize(("dtype", "value"), [
    (pl.Int8, 100), (pl.UInt8, 200), (pl.Int16, 30_000), (pl.UInt16, 60_000),
    (pl.Int32, 2_000_000_000), (pl.UInt32, 4_000_000_000), (pl.Int64, 2**40),
])
def test_a_sum_does_not_overflow_the_dtype_of_its_column(dtype, value, account):
    # From month-ends and mid-month dates, which roll separately.
    for day in (1, 31):
        dates = [date(2024, m, min(day, calendar.monthrange(2024, m)[1])) for m in (1, 2, 3, 4)]
        d = pl.DataFrame({"account": ["a"] * 4, "date": dates, "x": pl.Series([value] * 4, dtype=dtype)})
        ratio = Ratio(WindowFeature("x", "sum", "3mo"), WindowFeature("x", "mean", "3mo"))
        out = run(d, [WindowFeature("x", "sum", "3mo"), WindowFeature("x", "sum"), ratio], account)
        assert out.row(-1)[3:] == (3 * value, 4 * value, 3.0)
        assert out.schema["x_sum_all"] == pl.Int64
        assert out.schema["x"] == dtype


@pytest.mark.parametrize("account", ["account", None])
def test_a_sum_of_a_float32_column_keeps_float64_precision(account):
    x = pl.Series([16_777_216.0, 1.0, 1.0, 1.0], dtype=pl.Float32)
    d = pl.DataFrame({"account": ["a"] * 4, "date": MONTHS[:4], "x": x})
    out = run(d, [WindowFeature("x", "sum")], account)
    assert out["x_sum_all"].to_list() == [16_777_216.0, 16_777_217.0, 16_777_218.0, 16_777_219.0]


def test_a_sum_of_an_int32_pandas_column_does_not_overflow():
    frame = pd.DataFrame({"date": pd.to_datetime(MONTHS[:2]), "x": pd.array([2_000_000_000] * 2, dtype="int32")})
    assert window_features(frame, [WindowFeature("x", "sum")], "date")["x_sum_all"].tolist() == [2_000_000_000, 4_000_000_000]


@pytest.mark.parametrize("window", ["3d", "1mo"])
@pytest.mark.parametrize("account", ["account", None])
@pytest.mark.parametrize(("operation", "dtype"), [
    ("sum", pl.Float64), ("sum", pl.Float32), ("mean", pl.Float64), ("mean", pl.Decimal(18, 2)),
])
@pytest.mark.parametrize("idle", [0.0, None])
def test_a_window_emptied_of_other_values_keeps_no_rounding_residue(idle, operation, dtype, account, window):
    # 40 days of amounts in cents, then 40 idle days, five times over: idle on month-ends and on other dates.
    amounts = random.Random(0)
    x = [round(amounts.uniform(0, 5000), 2) if i % 80 < 40 else idle for i in range(400)]
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(400)]
    d = pl.DataFrame({"account": ["a"] * 400, "date": dates, "x": pl.Series(x, dtype=pl.Float64).cast(dtype), "n": range(400)})
    feature = WindowFeature("x", operation, window)
    ratio = Ratio(WindowFeature("n", "last", window), feature)
    out = run(d, [feature, ratio, WindowFeature("x", "max", window), WindowFeature("n", "first", window)], account)
    empty = out.filter(pl.col(f"x_max_{window}").fill_null(0) == 0, pl.col(f"n_first_{window}").is_not_null())
    assert len(empty) > 40
    zero = None if idle is None and operation == "mean" else "0.0"  # as text, to tell 0.0 from -0.0
    assert empty[feature.name].cast(pl.String).unique().to_list() == [zero]
    assert empty[ratio.name].null_count() == len(empty)


def test_a_sum_and_mean_keep_nan_and_inf_while_they_are_in_the_window():
    d = pl.DataFrame({"date": MONTHS, "x": [0.0, math.nan, 0.0, math.inf, 0.0]})
    out = window_features(d, [WindowFeature("x", "sum", "1mo"), WindowFeature("x", "mean", "1mo")], "date")
    for name in ("x_sum_1mo", "x_mean_1mo"):
        assert [str(v) for v in out[name]] == ["None", "nan", "0.0", "inf", "0.0"]


@pytest.mark.parametrize(("operation", "x", "expected"), [
    ("sum", pl.Series([0, 0, 3], dtype=pl.Int64), pl.Series([None, 0, 3], dtype=pl.Int64)),
    ("sum", pl.Series([0, 0, 3], dtype=pl.Decimal(18, 2)), pl.Series([None, 0, 3], dtype=pl.Decimal(38, 2))),
    ("mean", pl.Series([0, 0, 3], dtype=pl.Int64), pl.Series([None, 0.0, 3.0])),
    ("mean", pl.Series([0, 0, 3], dtype=pl.Duration("ms")), pl.Series([None, 0, 3], dtype=pl.Duration("ms"))),
    ("mean", pl.Series([date(2024, 1, 1)] * 3), pl.Series([None, *[datetime(2024, 1, 1)] * 2], dtype=pl.Datetime("us"))),
])
def test_a_sum_and_mean_keep_the_type_polars_gives_them(operation, x, expected):
    d = pl.DataFrame({"date": MONTHS[:3], "x": x})
    out = window_features(d, [WindowFeature("x", operation, "1mo")], "date")[f"x_{operation}_1mo"]
    assert out.dtype == expected.dtype
    assert out.to_list() == expected.to_list()
