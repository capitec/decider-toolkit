import math

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.pipeline import missing_as
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

from ._columns import as_expr, on_pandas, on_polars


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def tiered_fee(
    amount: float | None,
    bracket: float,
    first_rate: float,
    excess_rate: float,
    cap: float = missing_as(math.inf),
) -> float:
    """
    Calculate a two-tier percentage fee with a cap, such as an initiation fee.

    `first_rate` applies to the amount up to `bracket` and `excess_rate` to the
    rest. The fee is not rounded, because it is usually financed into the loan.

    Parameters
    ----------
    amount : float | None | PandasSeries | PolarsExpr | PolarsSeries
        Loan amount the fee is charged on.
    bracket : float
        Amount up to which `first_rate` applies.
    first_rate : float
        Fee share of the amount up to `bracket` (0.1 is 10%).
    excess_rate : float
        Fee share of the amount above `bracket`.
    cap : float, default=inf
        Largest fee charged; missing means no cap. A loan that charges no fee binds
        it to 0.

    Returns
    -------
    float | PandasSeries | PolarsExpr | PolarsSeries
        The return type matches the type of `amount`, and keeps its name. A
        missing amount gives NaN, as a number and in a column alike.

    Notes
    -----
    The fee is calculated as:
        fee = min(max(amount - bracket, 0) * excess_rate + min(amount, bracket) * first_rate, cap)

    Examples
    --------
    >>> tiered_fee(5000.0, bracket=1000.0, first_rate=0.165, excess_rate=0.1, cap=1050.0)
    565.0
    >>> tiered_fee(20000.0, bracket=1000.0, first_rate=0.165, excess_rate=0.1, cap=1050.0)
    1050.0

    >>> import polars as pl
    >>> pl.DataFrame({"loan": [500.0, 5000.0]}).with_columns(
    ...     fee=tiered_fee(pl.col("loan"), 1000.0, 0.165, 0.1, cap=1050.0)
    ... )
    shape: (2, 2)
    ┌────────┬───────┐
    │ loan   ┆ fee   │
    │ ---    ┆ ---   │
    │ f64    ┆ f64   │
    ╞════════╪═══════╡
    │ 500.0  ┆ 82.5  │
    │ 5000.0 ┆ 565.0 │
    └────────┴───────┘
    """
    if amount is None or math.isnan(amount):
        return math.nan
    return min(max(amount - bracket, 0.0) * excess_rate + min(amount, bracket) * first_rate, cap)


@tiered_fee.register
def _tiered_fee_expr(
    amount: Expr,
    bracket: Expr | float,
    first_rate: Expr | float,
    excess_rate: Expr | float,
    cap: Expr | float = math.inf,
) -> Expr:
    bracket, first_rate, excess_rate, cap = map(as_expr, (bracket, first_rate, excess_rate, cap))
    fee = pl.min_horizontal(
        pl.max_horizontal(amount - bracket, pl.lit(0.0)) * excess_rate
        + pl.min_horizontal(amount, bracket) * first_rate,
        cap,
    )
    # min_ and max_horizontal skip null and NaN, so a missing input is checked for explicitly; a missing cap is no cap.
    # Only a float can be NaN, and polars has no is_nan for a Decimal.
    present = pl.all_horizontal(e.is_not_null() & e.cast(pl.Float64).is_not_nan()
                                for e in (amount, bracket, first_rate, excess_rate))
    return pl.when(present).then(fee).otherwise(math.nan).name.keep()


@tiered_fee.register
def _tiered_fee_polars(
    amount: PolarsSeries,
    bracket: PolarsSeries | float,
    first_rate: PolarsSeries | float,
    excess_rate: PolarsSeries | float,
    cap: PolarsSeries | float = math.inf,
) -> PolarsSeries:
    return on_polars(_tiered_fee_expr, amount.name, amount=amount, bracket=bracket, first_rate=first_rate,
                     excess_rate=excess_rate, cap=cap)


@tiered_fee.register
def _tiered_fee_pandas(
    amount: PandasSeries,
    bracket: PandasSeries | float,
    first_rate: PandasSeries | float,
    excess_rate: PandasSeries | float,
    cap: PandasSeries | float = math.inf,
) -> PandasSeries:
    return on_pandas(_tiered_fee_expr, amount, amount=amount, bracket=bracket, first_rate=first_rate,
                     excess_rate=excess_rate, cap=cap)
