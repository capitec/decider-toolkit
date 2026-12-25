import math
import random
from decimal import Decimal

import polars as pl
import pytest

from decikit.analytics.lending import instalment, principal
from decikit.types.data_frame import PandasSeries
from tests.testing import Parameters, TestCase

test = TestCase(principal)


# Expected values from the loan take-up reference (naedo_capital in loan_takeup/lib/loan_math.py),
# the capital a 3000 debit order repays.
test.add_test(
    name="monthly_loan_takeup_reference",
    description="Verifies the principal a monthly instalment repays against the loan take-up reference.",
    parameters=Parameters(
        instalment={"instalment": [3000.0]},
        annual_rate={"annual_rate": [0.2275]},
        term={"term": [36]},
        monthly_fee={"monthly_fee": [69.0]},
    ),
    expected={"instalment": [77482.23]},
)


test.add_test(
    name="fortnightly_loan_takeup_reference",
    description=(
        "Verifies the principal a fortnightly instalment repays, with insurance, broken-period interest"
        " and a capitalised fee, against the loan take-up reference."
    ),
    parameters=Parameters(
        instalment={"instalment": [3000.0]},
        annual_rate={"annual_rate": [0.245]},
        term={"term": [72]},
        monthly_fee={"monthly_fee": [69.0]},
        insurance_rate={"insurance_rate": [0.009]},
        broken_period_days={"broken_period_days": [15.0]},
        capitalised_fee={"capitalised_fee": [34.0]},
        periods_per_year=26.0,
    ),
    expected={"instalment": [192869.12]},
)


test.add_test(
    name="weekly_loan_takeup_reference",
    description="Verifies the principal a weekly instalment repays against the loan take-up reference.",
    parameters=Parameters(
        instalment={"instalment": [3000.0]},
        annual_rate={"annual_rate": [0.2775]},
        term={"term": [6]},
        monthly_fee={"monthly_fee": [60.0]},
        insurance_rate={"insurance_rate": [0.0045]},
        broken_period_days={"broken_period_days": [10.0]},
        capitalised_fee={"capitalised_fee": [19.73]},
        periods_per_year=52.0,
    ),
    expected={"instalment": [71229.15]},
)


test.add_test(
    name="zero_rate",
    description="Verifies an interest-free instalment repays instalment times the term, less the fees.",
    parameters=Parameters(
        instalment={"instalment": [100.0, 109.17]}, annual_rate=0.0, term=12,
        monthly_fee={"monthly_fee": [0.0, 10.0]},
    ),
    expected={"instalment": [1200.0, 1200.04]},
)


test.add_test(
    name="missing_instalment_gives_nan",
    description="Verifies a missing instalment has no principal in every form, NaN in a pandas Series included.",
    parameters=Parameters(instalment={"instalment": [3000.0, None]}, annual_rate=0.2275, term=36, monthly_fee=69.0),
    expected={"instalment": [77482.23, math.nan]},
)


test.add_test(
    name="missing_fees_count_as_zero",
    description="Verifies a missing monthly fee or capitalised fee in a column counts as 0, in every form.",
    parameters=Parameters(
        instalment={"instalment": [100.0, 109.17]}, annual_rate=0.0, term=12,
        monthly_fee={"monthly_fee": [None, 10.0]}, capitalised_fee={"capitalised_fee": [None, 0.0]},
    ),
    expected={"instalment": [1200.0, 1200.04]},
)


test.add_test(
    name="pandas_series_keeps_its_name",
    description="Verifies a named pandas Series of instalments gives principals under the same name.",
    parameters=Parameters(instalment=PandasSeries([3000.0], name="limit"), annual_rate=0.2275, term=36,
                          monthly_fee=69.0),
    expected=PandasSeries([77482.23], name="limit"),
)


@pytest.mark.parametrize("loan", [1000.0, 25000.0, 250000.0])
@pytest.mark.parametrize("periods_per_year", [12.0, 26.0, 52.0])
def test_inverts_instalment(loan, periods_per_year):
    terms = dict(annual_rate=0.245, term=48, monthly_fee=69.0, broken_period_days=12.0, capitalised_fee=20.0,
                 periods_per_year=periods_per_year)
    payment = instalment(loan, **terms)
    # Repaying with the instalment rounded to cents moves the principal by less than a cent per period.
    assert principal(payment, **terms) == pytest.approx(loan, abs=0.01 * 48 * periods_per_year / 12)


@pytest.mark.parametrize("engine", ["interpreted", "fused", "polars"])
def test_bound_step_matches_the_direct_call(engine):
    step = principal.bind(periods_per_year=26.0)
    frame = pl.DataFrame({
        "instalment": [3000.0, 3000.0, None], "annual_rate": [0.245, 0.2775, 0.2], "term": [72, 6, 12],
        "monthly_fee": [69.0, 60.0, 0.0], "insurance_rate": [0.009, 0.0045, 0.0],
    })

    got = step.run(frame, engine=engine)["principal"].to_list()

    rows = frame.drop("instalment").to_dicts()
    # In a pipeline a missing input reads as NaN, so the loops around the step still pack into one kernel.
    assert got[:2] == [principal(3000.0, periods_per_year=26.0, **rows[0]),
                       principal(3000.0, periods_per_year=26.0, **rows[1])]
    assert math.isnan(got[2])



def test_a_half_cent_rounds_alike_as_a_number_and_in_a_column():
    loans = pl.DataFrame({"instalment": [67.27, 74.26], "annual_rate": [0.0, 0.0], "term": [24, 6],
                          "capitalised_fee": [3.995, 38.715]})
    numbers = [principal(**row) for row in loans.to_dicts()]
    assert numbers == [1610.49, 406.85]  # the exact doubles are just above the half cent
    assert principal(**{c: loans[c] for c in loans.columns}).to_list() == numbers
    assert principal(**{c: loans[c].to_pandas() for c in loans.columns}).tolist() == numbers
    assert loans.select(principal(**{c: pl.col(c) for c in loans.columns})).to_series().to_list() == numbers


# One-month loans whose principal, to the nearest cent, needs a cent more than the limit.
OVER_THE_LIMIT = pl.DataFrame({
    "instalment": [10851.41, 13849.44, 12623.18], "annual_rate": [0.2286, 0.1562, 0.1476], "term": [1, 1, 1],
    "monthly_fee": [0.0, 69.0, 0.0], "broken_period_days": [15.0, 15.0, 30.0], "insurance_rate": [0.0, 0.0, 0.003],
})


def test_its_own_instalment_is_never_above_the_limit():
    rows = OVER_THE_LIMIT.to_dicts()
    amounts = [principal(**row) for row in rows]
    assert amounts == [10750.41, 13761.10, 12435.01]
    for amount, row in zip(amounts, rows):
        limit = row.pop("instalment")
        assert instalment(amount, **row) <= limit
    assert principal(**{c: OVER_THE_LIMIT[c] for c in OVER_THE_LIMIT.columns}).to_list() == amounts


@pytest.mark.parametrize("engine", ["interpreted", "fused", "polars"])
def test_a_bound_step_keeps_its_instalment_within_the_limit(engine):
    assert principal.bind().run(OVER_THE_LIMIT, engine=engine)["principal"].to_list() == [10750.41, 13761.10, 12435.01]


_rng = random.Random(0)
# Random loans whose limit is not a whole cent, such as an affordable instalment worked out from an income.
BETWEEN_CENTS = pl.DataFrame([
    {"instalment": _rng.uniform(50.0, 20000.0), "annual_rate": _rng.choice([0.0, _rng.uniform(0.05, 0.28)]),
     "term": _rng.choice([1, 2, 6, 12, 24, 60, 84]), "monthly_fee": _rng.choice([0.0, 69.0]),
     "insurance_rate": _rng.choice([0.0, 0.0045]), "broken_period_days": float(_rng.randint(0, 30))}
    for _ in range(2000)
])


def test_a_limit_between_cents_repays_what_the_cent_below_it_does():
    assert principal(7633.528, 0.12, 24) == principal(7633.52, 0.12, 24) == 163783.44
    rows = BETWEEN_CENTS.to_dicts()
    amounts = [principal(**row) for row in rows]
    for amount, row in zip(amounts, rows):
        limit = row.pop("instalment")
        assert instalment(amount, **row) <= limit
    assert principal(**{c: BETWEEN_CENTS[c] for c in BETWEEN_CENTS.columns}).to_list() == amounts


@pytest.mark.parametrize("engine", ["interpreted", "fused", "polars"])
def test_a_bound_step_keeps_a_limit_between_cents(engine):
    expected = [principal(**row) for row in BETWEEN_CENTS.to_dicts()]
    assert principal.bind().run(BETWEEN_CENTS, engine=engine)["principal"].to_list() == expected


@pytest.mark.parametrize("dtype", [pl.Decimal(18, 3), pl.Int64])
def test_a_decimal_or_int_column_gives_the_principal_of_its_numbers(dtype):
    limits = [Decimal("7633.528"), Decimal("3000")] if dtype == pl.Decimal(18, 3) else [7633, 3000]
    expected = [principal(float(x), 0.12, 24) for x in limits]
    column = pl.Series("limit", limits, dtype=dtype)

    assert principal(column, 0.12, 24).to_list() == expected
    lazy = pl.LazyFrame({"limit": column}).select(principal(pl.col("limit"), 0.12, 24))
    assert lazy.collect().to_series().to_list() == expected


def test_float32_columns_give_the_principal_of_their_numbers():
    limits = pl.DataFrame({"instalment": [1_000_000.0, 7633.5], "annual_rate": [0.245, 0.1275]}).cast(pl.Float32)
    expected = [principal(**row, term=72) for row in limits.to_dicts()]

    assert principal(**{c: limits[c] for c in limits.columns}, term=72).to_list() == expected
    assert principal(**{c: limits[c].to_pandas() for c in limits.columns}, term=72).tolist() == expected
    lazy = limits.lazy().select(principal(**{c: pl.col(c) for c in limits.columns}, term=72)).collect()
    assert lazy["instalment"].to_list() == expected
