import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

TOP_LEVELS = 3
"""How many of the most common levels are reported."""


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def describe_categorical(data: PolarsLazyFrame) -> PolarsLazyFrame:
    """
    Describe every categorical feature of a frame, one row per feature.

    Gives the number of levels, the three most common levels with their counts and
    shares, and the share of the rarest level, to judge a feature before binning it.

    Parameters
    ----------
    data : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        Frame of features. Only the String, Categorical, Enum and Boolean columns are
        described.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The same kind of frame as ``data``, with one row per categorical column and
        the columns:

        - ``feature``: column name
        - ``count``: rows that are not missing
        - ``missing_count``, ``missing_share``: null rows, and their share of all rows
        - ``n_unique``: number of levels
        - ``top_1``, ``top_1_count``, ``top_1_share``, and the same for ``top_2`` and
          ``top_3``: the most common levels, their counts and their shares of ``count``;
          null when the feature has fewer levels
        - ``min_level_share``: share of ``count`` held by the rarest level

        Levels are Strings and shares run from 0 to 1. With no categorical columns the
        frame is empty but has these columns.

    Notes
    -----
    Null is missing, not a level. Levels of equal count are ordered by level, so the
    result is the same on every run. A Boolean level is ``"true"`` or ``"false"``.

    Changed from Credit Crate: was ``describe_categorical_features``, for String columns
    only. Covers Categorical, Enum and Boolean too; reports ``top_1`` to ``top_3``
    instead of the second-mode tie rule that dropped the second level when it tied the
    third; adds ``min_level_share``; renames ``null`` and ``cardinality`` to
    ``missing_count`` and ``n_unique``; reports shares from 0 to 1 instead of
    percentages; and returns a LazyFrame for a LazyFrame instead of an eager frame.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({"color": ["red", "blue", "red", "green", None], "gender": ["m", "m", "m", "f", "f"]})
    >>> describe_categorical(df).select("feature", "count", "missing_count", "n_unique", "top_1", "top_1_share", "top_3", "min_level_share")
    shape: (2, 8)
    ┌─────────┬───────┬───────────────┬──────────┬───────┬─────────────┬───────┬─────────────────┐
    │ feature ┆ count ┆ missing_count ┆ n_unique ┆ top_1 ┆ top_1_share ┆ top_3 ┆ min_level_share │
    │ ---     ┆ ---   ┆ ---           ┆ ---      ┆ ---   ┆ ---         ┆ ---   ┆ ---             │
    │ str     ┆ i64   ┆ i64           ┆ i64      ┆ str   ┆ f64         ┆ str   ┆ f64             │
    ╞═════════╪═══════╪═══════════════╪══════════╪═══════╪═════════════╪═══════╪═════════════════╡
    │ color   ┆ 4     ┆ 1             ┆ 3        ┆ red   ┆ 0.5         ┆ green ┆ 0.25            │
    │ gender  ┆ 5     ┆ 0             ┆ 2        ┆ m     ┆ 0.6         ┆ null  ┆ 0.4             │
    └─────────┴───────┴───────────────┴──────────┴───────┴─────────────┴───────┴─────────────────┘
    """
    schema = data.collect_schema()
    features = [name for name, dtype in schema.items() if dtype in (pl.String, pl.Boolean) or isinstance(dtype, (pl.Categorical, pl.Enum))]
    if not features:
        return pl.LazyFrame(schema=_output_schema())
    return pl.concat([_describe(data, name) for name in features], how="vertical_relaxed")


@describe_categorical.register
def _describe_categorical_polars(data: PolarsDataFrame) -> PolarsDataFrame:
    return describe_categorical(data.lazy()).collect()


@describe_categorical.register
def _describe_categorical_pandas(data: PandasDataFrame) -> PandasDataFrame:
    return describe_categorical(pl.from_pandas(data).lazy()).collect().to_pandas()


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _output_schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "feature": pl.String, "count": pl.Int64, "missing_count": pl.Int64,
        "missing_share": pl.Float64, "n_unique": pl.Int64,
    }
    for k in range(1, TOP_LEVELS + 1):
        schema |= {f"top_{k}": pl.String, f"top_{k}_count": pl.Int64, f"top_{k}_share": pl.Float64}
    schema["min_level_share"] = pl.Float64
    return schema


def _describe(data: pl.LazyFrame, name: str) -> pl.LazyFrame:
    """One row of statistics for column `name`."""
    level = pl.col(name).cast(pl.String).alias("level")
    levels = (
        data.select(level)
        .filter(pl.col("level").is_not_null())
        .group_by("level")
        .agg(n=pl.len())
        .sort(["n", "level"], descending=[True, False])
    )
    top = []
    for k in range(TOP_LEVELS):
        n = pl.col("n").slice(k, 1).first()
        top += [
            pl.col("level").slice(k, 1).first().alias(f"top_{k + 1}"),
            n.cast(pl.Int64).alias(f"top_{k + 1}_count"),
            (n / pl.col("n").sum()).alias(f"top_{k + 1}_share"),
        ]
    summary = levels.select(
        pl.col("n").sum().cast(pl.Int64).fill_null(0).alias("count"),
        pl.len().cast(pl.Int64).alias("n_unique"),
        *top,
        (pl.col("n").min() / pl.col("n").sum()).alias("min_level_share"),
    )
    totals = data.select(
        pl.lit(name).alias("feature"),
        pl.col(name).null_count().cast(pl.Int64).alias("missing_count"),
        pl.when(pl.len() > 0).then(pl.col(name).null_count() / pl.len()).alias("missing_share"),
    )
    return totals.join(summary, how="cross").select(*_output_schema())
