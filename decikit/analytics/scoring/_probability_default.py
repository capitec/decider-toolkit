import math

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.pipeline._engine.params import param
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

# The good:bad log-odds are clamped to this before exponentiating, so a very high score can't overflow.
MAX_LOG_ODDS = 15


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def probability_default(
    credit_score: float | None,
    pdo: int = param(20),
    base_score: int = param(660),
    base_odds: int = param(15),
) -> float | None:
    """
    Calculate probability of default (PD) from a credit score using the logistic
    (log-odds) transformation, the inverse of `credit_score`.

    The PD is calculated using:
        factor = pdo / ln(2)
        offset = base_score - ln(base_odds) * factor
        odds   = exp((credit_score - offset) / factor)
        PD     = 1 - odds / (1 + odds)

    Parameters
    ----------
    credit_score : int | float | None | PandasSeries | PolarsExpr | PolarsSeries
        Credit score values from which the probability of default is derived.
    pdo : int, default=20
        Number of score points required to double the odds of default.
    base_score : int, default=660
        The score at which the odds of default equal 1:`base_odds`.
    base_odds : int, default=15
        The good:bad odds at `base_score`.

    Returns
    -------
    float | None | PandasSeries | PolarsExpr | PolarsSeries
        The return type matches the input type (Polars or Pandas).
        Probability of default values, rounded to 7 decimals; a missing score
        (`None` or NaN) has no PD. The output retains the original column name.

    Notes
    -----
    The good:bad log-odds are clamped to ``MAX_LOG_ODDS`` before exponentiation to
    prevent overflow at very high scores, so PD never falls below about 3.06e-7
    (scores above about 1015 with the defaults). This is a numerical guard,
    independent of ``base_odds``.

    Changed from Credit Crate: `points_to_double_the_odds`, `anchor_score` and
    `target_odds` are renamed `pdo`, `base_score` and `base_odds`, as in
    `credit_score`.

    Examples
    --------
    >>> probability_default(660)
    0.0625
    >>> probability_default(None) is None
    True

    >>> # Using Pandas
    >>> import pandas as pd
    >>> probability_default(pd.Series([760, 700, 540], name="score"))
    0    0.002079
    1    0.016393
    2    0.810127
    Name: score, dtype: float32

    >>> # Using Polars
    >>> import polars as pl
    >>> pl.DataFrame({"score": [760, 700, 540]}).with_columns(pd=probability_default(pl.col("score")))
    shape: (3, 2)
    ┌───────┬──────────┐
    │ score ┆ pd       │
    │ ---   ┆ ---      │
    │ i64   ┆ f32      │
    ╞═══════╪══════════╡
    │ 760   ┆ 0.002079 │
    │ 700   ┆ 0.016393 │
    │ 540   ┆ 0.810127 │
    └───────┴──────────┘
    """
    if credit_score is None or math.isnan(credit_score):
        return None

    factor = pdo / math.log(2)
    offset = base_score - math.log(base_odds) * factor

    odds = math.exp(min(MAX_LOG_ODDS, (credit_score - offset) / factor))
    return round(1 - odds / (1 + odds), 7)


@probability_default.register
def _probability_default_int(
    credit_score: int,
    pdo: int = 20,
    base_score: int = 660,
    base_odds: int = 15,
) -> float:
    # Scores are usually whole numbers; the float overload above is the one a pipeline compiles.
    return probability_default(float(credit_score), pdo, base_score, base_odds)


@probability_default.register
def _probability_default_expr(
    credit_score: Expr,
    pdo: int = 20,
    base_score: int = 660,
    base_odds: int = 15,
) -> Expr:
    credit_score = credit_score.cast(pl.Float64).fill_nan(None)
    factor: pl.Expr = pl.lit(factor_value := pdo / math.log(2))
    offset: pl.Expr = pl.lit(base_score - (math.log(base_odds) * factor_value))
    odds: pl.Expr = pl.min_horizontal(pl.lit(MAX_LOG_ODDS), (credit_score - offset) / factor).exp()
    return (
        pl.when(credit_score.is_not_null())
        .then((pl.lit(1) - odds / (pl.lit(1) + odds)).round(7))
        .otherwise(None)
        .cast(pl.Float32)
        # The input's name: `pl.lit(1) - ...` would otherwise name it "literal".
        .name.keep()
    )


@probability_default.register
def _probability_default_polars(
    credit_score: PolarsSeries,
    pdo: int = 20,
    base_score: int = 660,
    base_odds: int = 15,
) -> PolarsSeries:
    column_name: str = credit_score.name
    return (
        credit_score.to_frame()
        .with_columns(
            _probability_default_expr(
                pl.col(column_name),
                pdo,
                base_score,
                base_odds,
            )
        )
        .to_series()
    )


@probability_default.register
def _probability_default_pandas(
    credit_score: PandasSeries,
    pdo: int = 20,
    base_score: int = 660,
    base_odds: int = 15,
) -> PandasSeries:
    output_name = getattr(credit_score, "name", "probability_default")
    column_name: str = output_name if output_name is not None else "__series__"
    result = (
        # A pandas float column marks a missing value NaN, which polars must see as null.
        pl.Series(name=column_name, values=credit_score.to_numpy(), strict=False, nan_to_null=True)
        .to_frame()
        .with_columns(
            _probability_default_expr(
                pl.col(column_name),
                pdo,
                base_score,
                base_odds,
            )
        )
        .to_pandas()[column_name]
    )
    result.name = output_name
    result.index = credit_score.index
    return result
