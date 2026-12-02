"""Pandas at the edges: analytics functions convert pandas input to polars, compute, and convert back."""
import polars as pl

from decikit.types.data_frame import PandasSeries, PolarsSeries


def series_from_pandas(series: PandasSeries, name: str) -> PolarsSeries:
    """`series` as a polars Series, named `name` when it has no name of its own.

    A pandas float column marks a missing value NaN, which polars must see as null.
    """
    converted = pl.from_pandas(series, nan_to_null=True)
    return converted.alias(str(series.name) if series.name is not None else name)
