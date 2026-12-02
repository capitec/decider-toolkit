"""Runs a lending function's Polars expression on Series, so its Series versions share one implementation."""
from collections.abc import Callable
from typing import Any

import polars as pl

from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries


def as_expr(value: Any) -> Expr:
    """`value` as an expression: a column stays one, a number becomes a literal."""
    return value if isinstance(value, pl.Expr) else pl.lit(value)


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
