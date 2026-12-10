import math

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.pipeline import param
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def credit_score(
    probability_default: float | None,
    pdo: int = param(20),
    base_score: int = param(660),
    base_odds: int = param(15),
) -> int | None:
    """
    Calculate credit score from probability of default using inverse logistic
    transformation.

    This function transforms a probability of default (PD) into a credit score using
    a standard credit scoring formula based on the log-odds ratio. The resulting score
    is interpretable: for every `pdo` point increase in score, the odds of default are
    halved.

    Parameters
    ----------
    probability_default : float | None | PandasSeries | PolarsExpr | PolarsSeries
        Probability of default values, ranging from 0 to 1.
    pdo : int, default=20
        Points to double the odds: the number of points required to double the odds
        (or halve the default rate).
    base_score : int, default=660
        The score at which the odds of default equal 1:`base_odds`.
    base_odds : int, default=15
        The good:bad odds at `base_score`.

    Returns
    -------
    int | None | PandasSeries | PolarsExpr | PolarsSeries
        The return type matches the input type (Polars or Pandas).
        Credit scores as integers, rounded to the nearest whole number; a missing
        probability (`None` or NaN) has no score. The output retains the original
        column name.

    Notes
    -----
    The credit score is calculated using the formula:
        Score = base_score - pdo * log₂(PD / (1 - PD) * base_odds)
    PD is clamped to [1e-10, 1 - 1e-10] first, so 0 and 1 give finite scores. The
    output is rounded to the nearest integer and cast to Int32.

    Changed from Credit Crate: `points_to_double_the_odds`, `anchor_score` and
    `target_odds` are renamed `pdo`, `base_score` and `base_odds`, and the column
    output is Int32 instead of Int16, which overflows for a large `pdo`.

    Examples
    --------
    >>> credit_score(0.04, pdo=20)
    674

    >>> # Using Pandas Series
    >>> import pandas as pd
    >>> pd_series = pd.Series([0.05, 0.10, 0.20], name="default_prob")
    >>> credit_score(pd_series)
    0    667
    1    645
    2    622
    Name: default_prob, dtype: int32

    >>> # Using Polars
    >>> import polars as pl
    >>> df = pl.DataFrame({"pd": [0.01, 0.05, 0.50]})
    >>> df.with_columns(credit_score(pl.col("pd")))
    shape: (3, 1)
    ┌─────┐
    │ pd  │
    │ --- │
    │ i32 │
    ╞═════╡
    │ 714 │
    │ 667 │
    │ 582 │
    └─────┘

    >>> # Using custom parameters for a different scoring scale
    >>> df.with_columns(score=credit_score(pl.col("pd"), pdo=50, base_score=500, base_odds=10))
    shape: (3, 2)
    ┌──────┬───────┐
    │ pd   ┆ score │
    │ ---  ┆ ---   │
    │ f64  ┆ i32   │
    ╞══════╪═══════╡
    │ 0.01 ┆ 665   │
    │ 0.05 ┆ 546   │
    │ 0.5  ┆ 334   │
    └──────┴───────┘
    """
    if probability_default is None or math.isnan(probability_default):
        return None

    factor = pdo / math.log(2)
    offset = base_score - math.log(base_odds) * factor

    pd = max(min(probability_default, 1 - 1e-10), 1e-10)
    return round(math.log((1 - pd) / pd) * factor + offset)


@credit_score.register
def _credit_score_expr(
    probability_default: Expr,
    pdo: int = 20,
    base_score: int = 660,
    base_odds: int = 15,
) -> Expr:
    probability_default = probability_default.cast(pl.Float64).fill_nan(None)
    factor: pl.Expr = pl.lit(factor_value := pdo / math.log(2))
    offset: pl.Expr = pl.lit(base_score - (math.log(base_odds) * factor_value))
    return (
        pl.when(probability_default.is_not_null())
        .then(
            (
                (
                    (
                        -pl.max_horizontal(
                            pl.min_horizontal(probability_default, pl.lit(1 - 1e-10)),
                            pl.lit(1e-10),
                        )
                        + pl.lit(1)
                    )
                    / pl.max_horizontal(
                        pl.min_horizontal(probability_default, pl.lit(1 - 1e-10)),
                        pl.lit(1e-10),
                    )
                ).log()
                * factor
                + offset
            )
            .round()
            .cast(pl.Int32)
        )
        .otherwise(None)
    )


@credit_score.register
def _credit_score_polars(
    probability_default: PolarsSeries,
    pdo: int = 20,
    base_score: int = 660,
    base_odds: int = 15,
) -> PolarsSeries:
    column_name: str = probability_default.name
    return (
        probability_default.to_frame()
        .with_columns(
            _credit_score_expr(
                pl.col(column_name),
                pdo,
                base_score,
                base_odds,
            )
        )
        .to_series()
    )


@credit_score.register
def _credit_score_pandas(
    probability_default: PandasSeries,
    pdo: int = 20,
    base_score: int = 660,
    base_odds: int = 15,
) -> PandasSeries:
    """Pandas Series"""
    output_name = getattr(probability_default, "name", "credit_score")
    column_name: str = output_name if output_name is not None else "__series__"
    result = (
        pl.Series(name=column_name, values=probability_default.to_numpy(), strict=False)
        .to_frame()
        .with_columns(
            _credit_score_expr(
                pl.col(column_name),
                pdo,
                base_score,
                base_odds,
            )
        )
        .to_pandas()[column_name]
    )
    result.name = output_name
    result.index = probability_default.index
    return result
