import math

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.pipeline import missing_as, param
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

from ._columns import as_expr, on_pandas, on_polars, round_exact


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def instalment(
    principal: float | None,
    annual_rate: float,
    term: int,
    monthly_fee: float = missing_as(0.0),
    insurance_rate: float = missing_as(0.0),
    broken_period_days: float = missing_as(0.0),
    capitalised_fee: float = missing_as(0.0),
    periods_per_year: float = param(12.0),
    decimals: int = param(2),
) -> float:
    """
    Calculate the level instalment that repays `principal` over `term` months.

    Instalments are due at the start of each period. The monthly fee, credit life
    insurance and interest for the broken period before the first instalment are
    included.

    Parameters
    ----------
    principal : float | None | PandasSeries | PolarsExpr | PolarsSeries
        Amount financed, including any fee financed into the loan.
    annual_rate : float
        Annual interest rate, as a share (0.245 is 24.5%).
    term : int
        Term in months.
    monthly_fee : float, default=0
        Service fee per month.
    insurance_rate : float, default=0
        Credit life premium per month, as a share of principal. It is charged in
        the rate, and one period's premium is added at payout.
    broken_period_days : float, default=0
        Days from the payout to the start of the first full period, charged as
        simple interest.
    capitalised_fee : float, default=0
        A fee added to the balance at payout but not charged insurance or
        broken-period interest, such as a pro-rata service fee.
    periods_per_year : float, default=12
        Instalments per year: 12 monthly, 26 fortnightly, 52 weekly.
    decimals : int, default=2
        Decimal places the instalment is rounded to.

    Returns
    -------
    float | PandasSeries | PolarsExpr | PolarsSeries
        The return type matches the type of `principal`, and keeps its name. A
        missing principal gives NaN, as a number and in a column alike.

    Notes
    -----
    With r the rate per period (from the monthly rate plus insurance) and n the
    number of periods (`term / 12 * periods_per_year`, to one decimal):
        pv = principal * (1 + broken_period_days * annual_rate / 365) + capitalised_fee + premium
        instalment = (pv * r * (1 + r)**(n - 1) + fee * ((1 + r)**(n - 1) - 1)) / ((1 + r)**n - 1)
    where fee is the service fee per period and premium one period's insurance,
    rounded to `decimals`. This is the order of operations of the loan take-up
    reference; it matches that reference to the cent in all but about one in a
    million random loans, where it differs by one cent.

    Examples
    --------
    >>> instalment(10000.0, annual_rate=0.12, term=12)
    879.69
    >>> instalment(1200.0, annual_rate=0.0, term=12)
    100.0

    >>> import polars as pl
    >>> pl.DataFrame({"loan": [10000.0, 20000.0]}).with_columns(
    ...     instalment=instalment(pl.col("loan"), annual_rate=0.12, term=12)
    ... )
    shape: (2, 2)
    ┌─────────┬────────────┐
    │ loan    ┆ instalment │
    │ ---     ┆ ---        │
    │ f64     ┆ f64        │
    ╞═════════╪════════════╡
    │ 10000.0 ┆ 879.69     │
    │ 20000.0 ┆ 1759.38    │
    └─────────┴────────────┘
    """
    if principal is None or math.isnan(principal):
        return math.nan
    periodic = ((1 + (annual_rate / 12 + insurance_rate)) ** 12) ** (1 / periods_per_year) - 1
    periods = round(term / 12 * periods_per_year, 1)
    fee = monthly_fee * 12 / periods_per_year
    premium = round(12 * principal * insurance_rate / periods_per_year, decimals)
    pv = principal + principal * broken_period_days * annual_rate / 365 + capitalised_fee + premium
    if periodic == 0:
        return round((pv + fee * (periods - 1)) / periods, decimals)
    grown = (1 + periodic) ** (periods - 1)
    return round((pv * (grown * periodic) + fee * (grown - 1)) / ((1 + periodic) ** periods - 1), decimals)


@instalment.register
def _instalment_expr(
    principal: Expr,
    annual_rate: Expr | float,
    term: Expr | int,
    monthly_fee: Expr | float = 0.0,
    insurance_rate: Expr | float = 0.0,
    broken_period_days: Expr | float = 0.0,
    capitalised_fee: Expr | float = 0.0,
    periods_per_year: float = 12.0,
    decimals: int = 2,
) -> Expr:
    principal, annual_rate, term = map(as_expr, (principal, annual_rate, term))
    monthly_fee, insurance_rate, broken_period_days, capitalised_fee = (
        as_expr(e).fill_null(0.0) for e in (monthly_fee, insurance_rate, broken_period_days, capitalised_fee))
    periodic = ((1 + (annual_rate / 12 + insurance_rate)) ** 12) ** (1 / periods_per_year) - 1
    periods = round_exact(term / 12 * periods_per_year, 1)
    fee = monthly_fee * 12 / periods_per_year
    premium = round_exact(12 * principal * insurance_rate / periods_per_year, decimals)
    pv = principal + principal * broken_period_days * annual_rate / 365 + capitalised_fee + premium
    grown = (1 + periodic) ** (periods - 1)
    level = (
        pl.when(periodic == 0)
        .then((pv + fee * (periods - 1)) / periods)
        .otherwise((pv * (grown * periodic) + fee * (grown - 1)) / ((1 + periodic) ** periods - 1))
    )
    return round_exact(level, decimals).fill_null(math.nan).name.keep()


@instalment.register
def _instalment_polars(
    principal: PolarsSeries,
    annual_rate: PolarsSeries | float,
    term: PolarsSeries | int,
    monthly_fee: PolarsSeries | float = 0.0,
    insurance_rate: PolarsSeries | float = 0.0,
    broken_period_days: PolarsSeries | float = 0.0,
    capitalised_fee: PolarsSeries | float = 0.0,
    periods_per_year: float = 12.0,
    decimals: int = 2,
) -> PolarsSeries:
    return on_polars(_instalment_expr, principal.name, principal=principal, annual_rate=annual_rate, term=term,
                     monthly_fee=monthly_fee, insurance_rate=insurance_rate, broken_period_days=broken_period_days,
                     capitalised_fee=capitalised_fee, periods_per_year=periods_per_year, decimals=decimals)


@instalment.register
def _instalment_pandas(
    principal: PandasSeries,
    annual_rate: PandasSeries | float,
    term: PandasSeries | int,
    monthly_fee: PandasSeries | float = 0.0,
    insurance_rate: PandasSeries | float = 0.0,
    broken_period_days: PandasSeries | float = 0.0,
    capitalised_fee: PandasSeries | float = 0.0,
    periods_per_year: float = 12.0,
    decimals: int = 2,
) -> PandasSeries:
    return on_pandas(_instalment_expr, principal, principal=principal, annual_rate=annual_rate, term=term,
                     monthly_fee=monthly_fee, insurance_rate=insurance_rate, broken_period_days=broken_period_days,
                     capitalised_fee=capitalised_fee, periods_per_year=periods_per_year, decimals=decimals)
