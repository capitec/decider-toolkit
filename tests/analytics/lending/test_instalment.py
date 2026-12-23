import math
import polars as pl
import pytest

from decikit.analytics.lending import instalment
from decikit.types.data_frame import PandasSeries
from tests.testing import Parameters, TestCase

test = TestCase(instalment)


test.add_test(
    name="annuity_due",
    description="Verifies a plain loan against the annuity-due formula: 10000 * 0.01 * 1.01**11 / (1.01**12 - 1).",
    parameters=Parameters(principal={"principal": [10000.0, 20000.0]}, annual_rate=0.12, term=12),
    expected={"principal": [879.69, 1759.38]},
)


# Expected values from the loan take-up reference (rate_factors and instalment in loan_takeup/lib/loan_math.py).
test.add_test(
    name="monthly_loan_takeup_reference",
    description="Verifies a monthly loan with a service fee against the loan take-up reference.",
    parameters=Parameters(
        principal={"principal": [20000.0]},
        annual_rate={"annual_rate": [0.2275]},
        term={"term": [36]},
        monthly_fee={"monthly_fee": [69.0]},
    ),
    expected={"principal": [823.62]},
)


test.add_test(
    name="fortnightly_loan_takeup_reference",
    description=(
        "Verifies a fortnightly loan with insurance, broken-period interest and a capitalised fee"
        " against the loan take-up reference."
    ),
    parameters=Parameters(
        principal={"principal": [50000.0]},
        annual_rate={"annual_rate": [0.245]},
        term={"term": [72]},
        monthly_fee={"monthly_fee": [69.0]},
        insurance_rate={"insurance_rate": [0.009]},
        broken_period_days={"broken_period_days": [15.0]},
        capitalised_fee={"capitalised_fee": [34.0]},
        periods_per_year=26.0,
    ),
    expected={"principal": [801.34]},
)


test.add_test(
    name="weekly_loan_takeup_reference",
    description="Verifies a short weekly loan with every charge against the loan take-up reference.",
    parameters=Parameters(
        principal={"principal": [3000.0]},
        annual_rate={"annual_rate": [0.2775]},
        term={"term": [6]},
        monthly_fee={"monthly_fee": [60.0]},
        insurance_rate={"insurance_rate": [0.0045]},
        broken_period_days={"broken_period_days": [10.0]},
        capitalised_fee={"capitalised_fee": [19.73]},
        periods_per_year=52.0,
    ),
    expected={"principal": [139.85]},
)


test.add_test(
    name="zero_rate",
    description="Verifies an interest-free loan repays principal in equal parts, the fee included.",
    parameters=Parameters(
        principal={"principal": [1200.0, 1200.0]}, annual_rate=0.0, term=12,
        monthly_fee={"monthly_fee": [0.0, 10.0]},
    ),
    expected={"principal": [100.0, 109.17]},
)


test.add_test(
    name="missing_principal_gives_nan",
    description="Verifies a missing principal has no instalment in every form, NaN in a pandas Series included.",
    parameters=Parameters(principal={"principal": [10000.0, None]}, annual_rate=0.12, term=12),
    expected={"principal": [879.69, math.nan]},
)


test.add_test(
    name="missing_fees_count_as_zero",
    description="Verifies a missing monthly fee or capitalised fee in a column counts as 0, in every form.",
    parameters=Parameters(
        principal={"principal": [1200.0, 1200.0]}, annual_rate=0.0, term=12,
        monthly_fee={"monthly_fee": [None, 10.0]}, capitalised_fee={"capitalised_fee": [None, 0.0]},
    ),
    expected={"principal": [100.0, 109.17]},
)


test.add_test(
    name="pandas_series_keeps_its_name",
    description="Verifies a named pandas Series of principals gives instalments under the same name.",
    parameters=Parameters(principal=PandasSeries([10000.0, 20000.0], name="loan"), annual_rate=0.12, term=12),
    expected=PandasSeries([879.69, 1759.38], name="loan"),
)


@pytest.mark.parametrize("engine", ["interpreted", "fused", "polars"])
def test_bound_step_matches_the_direct_call(engine):
    step = instalment.bind(periods_per_year=26.0)
    frame = pl.DataFrame({
        "principal": [50000.0, 3000.0, None], "annual_rate": [0.245, 0.2775, 0.2], "term": [72, 6, 12],
        "monthly_fee": [69.0, 60.0, 0.0], "insurance_rate": [0.009, 0.0045, 0.0],
    })

    got = step.run(frame, engine=engine)["instalment"].to_list()

    rows = frame.drop("principal").to_dicts()
    # In a pipeline a missing input reads as NaN, so the loops around the step still pack into one kernel.
    assert got[:2] == [instalment(50000.0, periods_per_year=26.0, **rows[0]),
                       instalment(3000.0, periods_per_year=26.0, **rows[1])]
    assert math.isnan(got[2])


def test_a_missing_value_is_nan_in_a_column_too():
    # The harness treats null and NaN alike, so check the column itself: NaN, never null, as in a pipeline.
    from decikit.analytics.lending import principal, tiered_fee

    missing = pl.Series("x", [None, 1000.0], dtype=pl.Float64)
    for got in (instalment(missing, annual_rate=0.12, term=12), principal(missing, annual_rate=0.12, term=12),
                tiered_fee(missing, bracket=1000.0, first_rate=0.1, excess_rate=0.1, cap=100.0)):
        assert got.null_count() == 0 and got.is_nan().to_list() == [True, False]



def test_a_half_cent_rounds_alike_as_a_number_and_in_a_column():
    loans = pl.DataFrame({"principal": [86370.10, 33223.10, 22654.50], "annual_rate": [0.0] * 3, "term": [4, 4, 60]})
    numbers = [instalment(**row) for row in loans.to_dicts()]
    assert numbers == [21592.53, 8305.77, 377.57]  # the exact doubles are just above, below and below the half cent
    assert instalment(**{c: loans[c] for c in loans.columns}).to_list() == numbers
    assert instalment(**{c: loans[c].to_pandas() for c in loans.columns}).tolist() == numbers
    assert loans.select(instalment(**{c: pl.col(c) for c in loans.columns})).to_series().to_list() == numbers


@pytest.mark.parametrize(("dtype", "loan"), [
    (pl.Int8, 100), (pl.UInt8, 200), (pl.Int16, 30_000), (pl.UInt16, 60_000), (pl.Int32, 2_000_000_000),
    (pl.UInt32, 4_000_000_000), (pl.Float32, 16_777_215),
])
def test_columns_of_a_narrow_type_give_the_instalment_of_their_numbers(dtype, loan):
    rates = {"annual_rate": 0.245, "insurance_rate": 0.0045}
    loans = pl.DataFrame({"principal": [loan], "term": [36], "monthly_fee": [69], "broken_period_days": [15],
                          "capitalised_fee": [34]}).cast(dtype)
    expected = [instalment(float(loan), term=36, monthly_fee=69.0, broken_period_days=15.0, capitalised_fee=34.0,
                           **rates)]

    assert instalment(**{c: loans[c] for c in loans.columns}, **rates).to_list() == expected
    assert instalment(**{c: loans[c].to_pandas() for c in loans.columns}, **rates).tolist() == expected
    lazy = loans.lazy().select(instalment(**{c: pl.col(c) for c in loans.columns}, **rates)).collect()
    assert lazy["principal"].to_list() == expected
