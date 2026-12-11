from collections.abc import Sequence

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

_STATISTICS = ("count", "missing_count", "missing_share", "n_unique", "mean", "std", "min", "p01", "p25",
               "median", "p75", "p99", "max", "zero_count", "negative_count", "top_1", "top_1_count", "top_1_share")
_INTEGER_STATISTICS = {"count", "missing_count", "n_unique", "zero_count", "negative_count", "top_1_count"}


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def describe_numeric(
    data: PolarsLazyFrame,
    special_values: Sequence[int | float] | None = None,
) -> PolarsLazyFrame:
    """
    Describe every numeric feature of a frame, one row per feature.

    Gives the counts, spread, percentiles and most common value needed to judge a
    feature before binning it, and counts how many rows hold each special value.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Frame of features. Only the numeric columns are described.
    special_values : list[float] | None, default=None
        Sentinel codes such as ``-999``. Each is counted in its own column and, like
        missing values, left out of every distribution statistic.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The same kind of frame as ``data``, with one row per numeric column and the
        columns:

        - ``feature``: column name
        - ``count``: rows that are neither missing nor special
        - ``missing_count``, ``missing_share``: null or NaN rows, and their share of all rows
        - ``n_unique``: distinct values among those counted
        - ``mean``, ``std`` (sample, ddof=1), ``min``, ``p01``, ``p25``, ``median``,
          ``p75``, ``p99``, ``max``
        - ``zero_count``, ``negative_count``
        - ``top_1``, ``top_1_count``, ``top_1_share``: the most common value, its
          count and its share of ``count``
        - ``special_<code>_count``: one column per special value

        Shares run from 0 to 1. With no numeric columns the frame is empty but has
        these columns.

    Notes
    -----
    Missing means null or NaN; neither is a value. A row is counted once: as missing,
    as one special value, or in ``count``, so ``count + missing_count`` plus the
    special counts is the number of rows. Percentiles interpolate linearly. When
    several values are equally common, ``top_1`` is the smallest. The statistics are
    Float64 (``top_1``, ``min`` and ``max`` too), so every feature fits one column.

    The special column name is the code with ``-`` written as ``m`` and ``.`` as ``_``,
    so ``-999`` gives ``special_m999_count`` and ``0.5`` gives ``special_0_5_count``.

    Changed from Credit Crate: was ``describe_continues``. Adds ``special_values``,
    ``p01``, ``p99``, ``zero_count``, ``negative_count`` and ``top_1``; renames
    ``null_count`` to ``missing_count`` and ``cardinality`` to ``n_unique``; drops the
    duplicate ``50%``; reports shares from 0 to 1 instead of percentages; counts NaN as
    missing; and returns a LazyFrame for a LazyFrame instead of an eager frame.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({"age": [25, 30, 35, -999, None], "balance": [0.0, 10.0, 10.0, 20.0, -5.0]})
    >>> describe_numeric(df, special_values=[-999]).select("feature", "count", "missing_count", "mean", "median", "top_1", "special_m999_count")
    shape: (2, 7)
    ┌─────────┬───────┬───────────────┬──────┬────────┬───────┬────────────────────┐
    │ feature ┆ count ┆ missing_count ┆ mean ┆ median ┆ top_1 ┆ special_m999_count │
    │ ---     ┆ ---   ┆ ---           ┆ ---  ┆ ---    ┆ ---   ┆ ---                │
    │ str     ┆ i64   ┆ i64           ┆ f64  ┆ f64    ┆ f64   ┆ i64                │
    ╞═════════╪═══════╪═══════════════╪══════╪════════╪═══════╪════════════════════╡
    │ age     ┆ 3     ┆ 1             ┆ 30.0 ┆ 30.0   ┆ 25.0  ┆ 1                  │
    │ balance ┆ 5     ┆ 0             ┆ 7.0  ┆ 10.0   ┆ 10.0  ┆ 0                  │
    └─────────┴───────┴───────────────┴──────┴────────┴───────┴────────────────────┘
    """
    values = [float(v) for v in special_values or ()]
    schema = data.collect_schema()
    features = [name for name, dtype in schema.items() if dtype.is_numeric()]
    if not features:
        return pl.LazyFrame(schema=_output_schema(values))
    rows = [_describe(data, name, values) for name in features]
    return pl.concat(rows, how="vertical_relaxed")


@describe_numeric.register
def _describe_numeric_polars(
    data: PolarsDataFrame,
    special_values: Sequence[int | float] | None = None,
) -> PolarsDataFrame:
    return describe_numeric(data.lazy(), special_values).collect()


@describe_numeric.register
def _describe_numeric_pandas(
    data: PandasDataFrame,
    special_values: Sequence[int | float] | None = None,
) -> PandasDataFrame:
    return describe_numeric(pl.from_pandas(data).lazy(), special_values).collect().to_pandas()


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _special_column(code: float) -> str:
    text = str(int(code)) if code == int(code) else repr(code)
    return f"special_{text.replace('-', 'm').replace('.', '_')}_count"


def _output_schema(values: Sequence[float]) -> dict[str, pl.DataType | type[pl.DataType]]:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"feature": pl.String}
    for name in _STATISTICS:
        schema[name] = pl.Int64 if name in _INTEGER_STATISTICS else pl.Float64
    for code in values:
        schema[_special_column(code)] = pl.Int64
    return schema


def _describe(data: pl.LazyFrame, name: str, values: Sequence[float]) -> pl.LazyFrame:
    """One row of statistics for column `name`, over the rows that are not missing or special."""
    column = pl.col(name).cast(pl.Float64)
    missing = column.is_null() | column.is_nan()
    is_special = column.is_in(pl.Series(list(values), dtype=pl.Float64).implode()) if values else pl.lit(False)
    kept = column.filter(~missing & ~is_special)
    # Counted on the column's own values: a cast merges distinct integers beyond 2**53.
    exact = pl.col(name).filter(~missing & ~is_special)
    top = exact.mode().min()
    count = kept.len()
    top_count = (exact == top).sum()
    expressions = [
        pl.lit(name).alias("feature"),
        count.cast(pl.Int64).alias("count"),
        missing.sum().cast(pl.Int64).alias("missing_count"),
        pl.when(pl.len() > 0).then(missing.sum() / pl.len()).alias("missing_share"),
        exact.n_unique().cast(pl.Int64).alias("n_unique"),
        kept.mean().alias("mean"),
        kept.std().alias("std"),
        kept.min().alias("min"),
        kept.quantile(0.01, interpolation="linear").alias("p01"),
        kept.quantile(0.25, interpolation="linear").alias("p25"),
        kept.median().alias("median"),
        kept.quantile(0.75, interpolation="linear").alias("p75"),
        kept.quantile(0.99, interpolation="linear").alias("p99"),
        kept.max().alias("max"),
        (kept == 0).sum().cast(pl.Int64).alias("zero_count"),
        (kept < 0).sum().cast(pl.Int64).alias("negative_count"),
        top.cast(pl.Float64).alias("top_1"),
        top_count.cast(pl.Int64).alias("top_1_count"),
        pl.when(count > 0).then(top_count / count).alias("top_1_share"),
        *(
            (column == code).sum().cast(pl.Int64).alias(_special_column(code))
            for code in values
        ),
    ]
    return data.select(expressions)
