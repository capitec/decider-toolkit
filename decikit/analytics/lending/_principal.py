import math

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.pipeline import missing_as, param
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

from ._columns import as_expr, on_pandas, on_polars, round_exact
from ._instalment import _instalment_expr


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def principal(
    instalment: float | None,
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
    Calculate the largest principal that `instalment` repays over `term` months.

    The inverse of `instalment`, with the same parameters. Use it for the most a
    client can afford to borrow, or to cap an instalment at a debit-order limit
    and lend what that limit repays.

    Parameters
    ----------
    instalment : float | None | PandasSeries | PolarsExpr | PolarsSeries
        Instalment per period, such as the affordable instalment or a debit-order
        limit.
    annual_rate : float
        Annual interest rate, as a share (0.245 is 24.5%).
    term : int
        Term in months.
    monthly_fee : float, default=0
        Service fee per month.
    insurance_rate : float, default=0
        Credit life premium per month, as a share of principal.
    broken_period_days : float, default=0
        Days from the payout to the start of the first full period.
    capitalised_fee : float, default=0
        A fee added to the balance at payout, as in `instalment`.
    periods_per_year : float, default=12
        Instalments per year: 12 monthly, 26 fortnightly, 52 weekly.
    decimals : int, default=2
        Decimal places the principal is rounded to.

    Returns
    -------
    float | PandasSeries | PolarsExpr | PolarsSeries
        The return type matches the type of `instalment`, and keeps its name. The
        principal includes any fee financed into the loan. A missing instalment
        gives NaN, as a number and in a column alike.

    Notes
    -----
    An instalment is a whole number of cents, so `instalment` is first rounded down
    to `decimals`. The principal is rounded to `decimals`, and taken a cent lower
    where its own instalment would come to more than that, so
    `instalment(principal(x, ...), ...)` is never above `x`; it can be a cent below
    `x` rounded down.

    Examples
    --------
    >>> principal(879.69, annual_rate=0.12, term=12)  # instalment(10000.0, 0.12, 12) is 879.69, rounded down
    9999.99
    >>> principal(100.0, annual_rate=0.0, term=12)
    1200.0
    """
    if instalment is None or math.isnan(instalment):
        return math.nan
    rounded = round(instalment, decimals)
    instalment = rounded if rounded <= instalment else round(rounded - 10.0 ** -decimals, decimals)
    periodic = ((1 + (annual_rate / 12 + insurance_rate)) ** 12) ** (1 / periods_per_year) - 1
    periods = round(term / 12 * periods_per_year, 1)
    fee = monthly_fee * 12 / periods_per_year
    adjustment = 1 + (annual_rate * broken_period_days / 365 + insurance_rate * 12 / periods_per_year)
    grown = (1 + periodic) ** (periods - 1)
    if periodic == 0:
        amount = round((instalment * periods - fee * (periods - 1) - capitalised_fee) / adjustment, decimals)
    else:
        pv = instalment * ((1 + periodic) ** periods - 1) - fee * (grown - 1)
        amount = round((pv / (grown * periodic) - capitalised_fee) / adjustment, decimals)
    # Rounded up, `amount` can need more than `instalment`: work out its own instalment as `instalment` does.
    premium = round(12 * amount * insurance_rate / periods_per_year, decimals)
    owed = amount + amount * broken_period_days * annual_rate / 365 + capitalised_fee + premium
    if periodic == 0:
        level = (owed + fee * (periods - 1)) / periods
    else:
        level = (owed * (grown * periodic) + fee * (grown - 1)) / ((1 + periodic) ** periods - 1)
    return round(amount - 10.0 ** -decimals, decimals) if round(level, decimals) > instalment else amount


@principal.register
def _principal_expr(
    instalment: Expr,
    annual_rate: Expr | float,
    term: Expr | int,
    monthly_fee: Expr | float = 0.0,
    insurance_rate: Expr | float = 0.0,
    broken_period_days: Expr | float = 0.0,
    capitalised_fee: Expr | float = 0.0,
    periods_per_year: float = 12.0,
    decimals: int = 2,
) -> Expr:
    annual_rate, term = map(as_expr, (annual_rate, term))
    monthly_fee, insurance_rate, broken_period_days, capitalised_fee = (
        as_expr(e).fill_null(0.0) for e in (monthly_fee, insurance_rate, broken_period_days, capitalised_fee))
    limit = instalment.cast(pl.Float64)
    rounded = round_exact(limit, decimals)
    instalment = pl.when(rounded <= limit).then(rounded).otherwise(round_exact(rounded - 10.0 ** -decimals, decimals))
    periodic = ((1 + (annual_rate / 12 + insurance_rate)) ** 12) ** (1 / periods_per_year) - 1
    periods = round_exact(term / 12 * periods_per_year, 1)
    fee = monthly_fee * 12 / periods_per_year
    adjustment = 1 + (annual_rate * broken_period_days / 365 + insurance_rate * 12 / periods_per_year)
    grown = (1 + periodic) ** (periods - 1)
    pv = instalment * ((1 + periodic) ** periods - 1) - fee * (grown - 1)
    amount = round_exact(
        pl.when(periodic == 0)
        .then((instalment * periods - fee * (periods - 1) - capitalised_fee) / adjustment)
        .otherwise((pv / (grown * periodic) - capitalised_fee) / adjustment),
        decimals,
    )
    over = _instalment_expr(amount, annual_rate, term, monthly_fee, insurance_rate, broken_period_days,
                            capitalised_fee, periods_per_year, decimals) > instalment
    lower = round_exact(amount - 10.0 ** -decimals, decimals)
    return pl.when(over).then(lower).otherwise(amount).fill_null(math.nan).name.keep()


@principal.register
def _principal_polars(
    instalment: PolarsSeries,
    annual_rate: PolarsSeries | float,
    term: PolarsSeries | int,
    monthly_fee: PolarsSeries | float = 0.0,
    insurance_rate: PolarsSeries | float = 0.0,
    broken_period_days: PolarsSeries | float = 0.0,
    capitalised_fee: PolarsSeries | float = 0.0,
    periods_per_year: float = 12.0,
    decimals: int = 2,
) -> PolarsSeries:
    return on_polars(_principal_expr, instalment.name, instalment=instalment, annual_rate=annual_rate, term=term,
                     monthly_fee=monthly_fee, insurance_rate=insurance_rate, broken_period_days=broken_period_days,
                     capitalised_fee=capitalised_fee, periods_per_year=periods_per_year, decimals=decimals)


@principal.register
def _principal_pandas(
    instalment: PandasSeries,
    annual_rate: PandasSeries | float,
    term: PandasSeries | int,
    monthly_fee: PandasSeries | float = 0.0,
    insurance_rate: PandasSeries | float = 0.0,
    broken_period_days: PandasSeries | float = 0.0,
    capitalised_fee: PandasSeries | float = 0.0,
    periods_per_year: float = 12.0,
    decimals: int = 2,
) -> PandasSeries:
    return on_pandas(_principal_expr, instalment, instalment=instalment, annual_rate=annual_rate, term=term,
                     monthly_fee=monthly_fee, insurance_rate=insurance_rate, broken_period_days=broken_period_days,
                     capitalised_fee=capitalised_fee, periods_per_year=periods_per_year, decimals=decimals)
