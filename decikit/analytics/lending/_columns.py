"""Lending columns: Series run the Polars expression, which rounds as the number version does."""
from collections.abc import Callable
from typing import Any

import polars as pl

from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries


def as_expr(value: Any) -> Expr:
    """`value`, a column or a number, as a Float64 expression, so that no arithmetic runs in a narrower column type."""
    # Multiplied, not cast: a cast would also turn text and dates into numbers.
    return (value if isinstance(value, pl.Expr) else pl.lit(value)) * pl.lit(1.0, dtype=pl.Float64)


def on_polars(expression: Callable[..., Expr], name: str, **arguments: Any) -> PolarsSeries:
    """`expression` run on the Series among `arguments` (numbers pass through), named `name`."""
    series = {key: value for key, value in arguments.items() if isinstance(value, pl.Series)}
    frame = pl.DataFrame([value.alias(key) for key, value in series.items()])
    columns = {key: pl.col(key) if key in series else value for key, value in arguments.items()}
    return frame.select(expression(**columns).alias(name)).to_series()


def on_pandas(expression: Callable[..., Expr], first: PandasSeries, **arguments: Any) -> PandasSeries:
    """As `on_polars`, for pandas Series; the result takes the name and index of `first`."""
    # A pandas float column marks a missing value NaN, which polars must see as null.
    converted = {
        key: pl.Series(key, value.to_numpy(), strict=False, nan_to_null=True)
        if isinstance(value, PandasSeries) else value
        for key, value in arguments.items()
    }
    name = first.name if first.name is not None else "__series__"
    result = on_polars(expression, name, **converted).to_pandas()
    result.name = first.name
    result.index = first.index
    return result


def round_exact(value: Expr, decimals: int) -> Expr:
    """`value` rounded to `decimals` as Python's `round` and a compiled step do: by the exact value of each double."""
    return value.map_batches(lambda values: _round_exact(values, decimals), is_elementwise=True)


def _round_exact(values: PolarsSeries, decimals: int) -> PolarsSeries:
    # Polars rounds the scaled float, which differs from the exact double only where it lands on a tie.
    scaled = values * 10.0 ** decimals
    ties = (scaled - scaled.floor() == 0.5).arg_true()
    return values.round(decimals).scatter(ties, [round(v, decimals) for v in values.gather(ties)])
