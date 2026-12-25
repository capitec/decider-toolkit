"""Pandas at the edges: analytics functions convert pandas input to polars, compute, and convert back."""
import polars as pl

from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsSeries


def series_from_pandas(series: PandasSeries, name: str) -> PolarsSeries:
    """`series` as a polars Series, named `name` when it has no name of its own.

    A pandas float column marks a missing value NaN, which polars must see as null.
    """
    converted = pl.from_pandas(series, nan_to_null=True)
    return converted.alias(str(series.name) if series.name is not None else name)


def with_columns_of(data: PandasDataFrame, computed: PolarsDataFrame, names: list[str]) -> PandasDataFrame:
    """`data` with the columns `names` of `computed`, whose rows are those of `data`, added or put in place.

    The other columns are those of `data` itself: polars and back changes their dtype, and an id beyond 2**53
    in a nullable column its value.
    """
    import pandas as pd

    added = computed.to_pandas()[names]
    added.index = data.index
    replaced = [name for name in names if name in data]
    # One concat, not a column at a time, which fragments a frame given many features.
    return pd.concat([data.assign(**added[replaced]), added.drop(columns=replaced)], axis=1)
