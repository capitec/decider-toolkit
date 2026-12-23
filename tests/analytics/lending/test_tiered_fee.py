import math
from datetime import date
from decimal import Decimal

import polars as pl
import pytest

from decikit.analytics.lending import tiered_fee
from decikit.types.data_frame import PandasSeries
from tests.testing import Parameters, TestCase

test = TestCase(tiered_fee)


test.add_test(
    name="below_above_and_over_the_cap",
    description="Verifies the fee below the bracket, above it, and where the cap applies.",
    parameters=Parameters(amount={"amount": [500.0, 1000.0, 5000.0, 20000.0]}, bracket=1000.0, first_rate=0.165,
                          excess_rate=0.1, cap=1050.0),
    expected={"amount": [82.5, 165.0, 565.0, 1050.0]},
)


test.add_test(
    name="no_cap",
    description="Verifies that without a cap the fee keeps growing with the amount.",
    parameters=Parameters(amount={"amount": [20000.0]}, bracket=1000.0, first_rate=0.165, excess_rate=0.1),
    expected={"amount": [2065.0]},
)


test.add_test(
    name="fee_terms_per_row",
    description="Verifies brackets, rates and caps given per row, including a cap of 0 for a loan that charges none.",
    parameters=Parameters(
        amount={"amount": [5000.0, 5000.0]},
        bracket={"bracket": [1000.0, 800.0]},
        first_rate={"first_rate": [0.165, 0.12]},
        excess_rate={"excess_rate": [0.1, 0.08]},
        cap={"cap": [1050.0, 0.0]},
    ),
    expected={"amount": [565.0, 0.0]},
)


test.add_test(
    name="missing_amount_gives_nan",
    description="Verifies a missing amount has no fee in every form, NaN in a pandas Series included.",
    parameters=Parameters(amount={"amount": [5000.0, None]}, bracket=1000.0, first_rate=0.165, excess_rate=0.1,
                          cap=1050.0),
    expected={"amount": [565.0, math.nan]},
)


test.add_test(
    name="pandas_series_keeps_its_name",
    description="Verifies a named pandas Series of amounts gives fees under the same name.",
    parameters=Parameters(amount=PandasSeries([500.0, 5000.0], name="loan"), bracket=1000.0, first_rate=0.165,
                          excess_rate=0.1, cap=1050.0),
    expected=PandasSeries([82.5, 565.0], name="loan"),
)


def test_matches_the_loan_takeup_initiation_fee():
    # initiation_fee in loan_takeup/lib/loan_math.py, which takes percentages.
    def reference(loan, bracket, pct_1, pct_2, cap):
        return min(max(loan - bracket, 0.0) * (pct_2 / 100) + min(loan, bracket) * (pct_1 / 100), cap)

    for loan in (0.0, 999.99, 1000.0, 7130.0, 61200.0):
        assert tiered_fee(loan, 1000.0, 16.5 / 100, 10.0 / 100, 1050.0) == reference(loan, 1000.0, 16.5, 10.0, 1050.0)


@pytest.mark.parametrize("engine", ["interpreted", "fused", "polars"])
def test_bound_step_matches_the_direct_call(engine):
    step = tiered_fee.bind()
    frame = pl.DataFrame({
        "amount": [500.0, 5000.0, 5000.0, None], "bracket": 1000.0, "first_rate": 0.165, "excess_rate": 0.1,
        "cap": [1050.0, 0.0, None, 1050.0],
    })

    got = step.run(frame, engine=engine)["tiered_fee"].to_list()

    # A missing cap is no cap.
    # In a pipeline a missing input reads as NaN, so the loops around the step still pack into one kernel.
    assert got[:3] == [82.5, 0.0, 565.0]
    assert math.isnan(got[3])


test.add_test(
    name="missing_cap_is_no_cap",
    description="Verifies a missing cap in a column leaves the fee uncapped, in every form.",
    parameters=Parameters(amount={"amount": [5000.0, 5000.0]}, bracket=1000.0, first_rate=0.165, excess_rate=0.1,
                          cap={"cap": [None, 0.0]}),
    expected={"amount": [565.0, 0.0]},
)


@pytest.mark.parametrize("argument", ["amount", "bracket", "first_rate", "excess_rate"])
def test_a_nan_input_gives_nan_in_a_column_as_in_a_number(argument):
    values = {"amount": 5000.0, "bracket": 1000.0, "first_rate": 0.165, "excess_rate": 0.1, argument: math.nan}
    assert math.isnan(tiered_fee(**values, cap=1050.0))
    assert tiered_fee(**{k: pl.Series(k, [v]) for k, v in values.items()}, cap=1050.0).is_nan().to_list() == [True]


@pytest.mark.parametrize("dtype", [pl.Decimal(18, 2), pl.Int64])
def test_a_decimal_or_int_column_gives_the_fee_of_its_numbers(dtype):
    amounts = [Decimal("86370.10"), Decimal("20000")] if dtype == pl.Decimal(18, 2) else [86370, 20000]
    terms = {"bracket": 1000.0, "first_rate": 0.165, "excess_rate": 0.1}
    expected = [tiered_fee(float(a), **terms) for a in amounts]
    column = pl.Series("amount", amounts, dtype=dtype)

    assert tiered_fee(column, **terms).to_list() == pytest.approx(expected)
    lazy = pl.LazyFrame({"amount": column}).select(tiered_fee(pl.col("amount"), **terms))
    assert lazy.collect().to_series().to_list() == pytest.approx(expected)


@pytest.mark.parametrize("dtype", [pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64])
def test_an_unsigned_amount_below_its_bracket_gives_the_fee_of_its_numbers(dtype):
    loans = pl.DataFrame({"amount": [50, 200], "bracket": [100, 100]}, schema={"amount": dtype, "bracket": dtype})
    rates = {"first_rate": 0.165, "excess_rate": 0.1}
    expected = [tiered_fee(50.0, 100.0, **rates), tiered_fee(200.0, 100.0, **rates)]

    assert tiered_fee(loans["amount"], loans["bracket"], **rates).to_list() == expected
    assert tiered_fee(loans["amount"].to_pandas(), loans["bracket"].to_pandas(), **rates).tolist() == expected
    lazy = loans.lazy().select(tiered_fee(pl.col("amount"), pl.col("bracket"), **rates)).collect()
    assert lazy["amount"].to_list() == expected


def test_a_float32_amount_gives_the_fee_of_its_number():
    amounts = pl.Series("amount", [2_621_931.0, 5000.1], dtype=pl.Float32)
    rates = {"bracket": 1000.0, "first_rate": 0.165, "excess_rate": 0.1}
    expected = [tiered_fee(amount, **rates) for amount in amounts]

    assert tiered_fee(amounts, **rates).to_list() == expected
    assert tiered_fee(amounts.to_pandas(), **rates).tolist() == expected


@pytest.mark.parametrize("argument", ["amount", "bracket"])
@pytest.mark.parametrize("values", [["5000"], [date(2026, 1, 1)]], ids=["text", "date"])
def test_a_column_that_is_not_a_number_is_refused(argument, values):
    terms = {"amount": pl.Series([5000.0]), "bracket": 1000.0, argument: pl.Series(values)}
    with pytest.raises(pl.exceptions.InvalidOperationError):
        tiered_fee(**terms, first_rate=0.165, excess_rate=0.1)
