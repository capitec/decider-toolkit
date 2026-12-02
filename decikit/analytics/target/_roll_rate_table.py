from collections.abc import Callable

import polars as pl

from decikit._utils.function_dispatch import decikit_function
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def roll_rate_table(
    transition_matrix: PolarsLazyFrame,
    min_roll_forward_rate: int | float = 0.5,
) -> PolarsLazyFrame:
    """
    Compute the roll-back, milling and roll-forward rate of each arrears band.

    For every band the counts of accounts that moved to a lower band, stayed, or moved to
    a higher band are turned into shares of the band's total, and the band from which
    accounts rarely cure is flagged.

    Parameters
    ----------
    transition_matrix : PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        The counts matrix from ``transition_matrix``: optional group columns, then
        ``from_band``, then one count column per to-band in band order.
    min_roll_forward_rate : float, default=0.5
        Roll-forward rate (0-1) from which a band is flagged as ``point_of_no_return``.

    Returns
    -------
    PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
        A frame of the same type as the input with the group columns, then ``band``
        (an Enum in band order), ``roll_back_rate``, ``roll_forward_rate``,
        ``milling_rate`` and ``point_of_no_return``.

    Notes
    -----
    Rates are 0-1 shares of the row total. Roll back is the sum left of the diagonal,
    milling the diagonal and roll forward the sum right of it, so the three add to 1. A
    band with no accounts has null rates and is not flagged. A band is a point of no
    return when:

        roll_forward_rate >= min_roll_forward_rate
        and roll_forward_rate > roll_back_rate and roll_forward_rate > milling_rate

    The band order is the order of the count columns. A pandas matrix loses its Enum, so
    the bands are re-cast from the columns.

    Changed from Credit Crate: was ``roll_rate_metrics``. It takes the counts matrix from
    ``transition_matrix`` and normalises it itself, ``ranges`` is renamed ``band``,
    ``default_candidate`` is renamed ``point_of_no_return``, and the flag uses
    ``>=`` for the threshold (cc used ``>``).

    Examples
    --------
    >>> import polars as pl
    >>> bands = ["0", "1-30", "31+"]
    >>> counts = pl.DataFrame({
    ...     "from_band": pl.Series(bands, dtype=pl.Enum(bands)),
    ...     "0": [80, 3, 1], "1-30": [15, 2, 2], "31+": [5, 5, 7],
    ... })
    >>> roll_rate_table(counts)
    shape: (3, 5)
    ┌──────┬────────────────┬───────────────────┬──────────────┬────────────────────┐
    │ band ┆ roll_back_rate ┆ roll_forward_rate ┆ milling_rate ┆ point_of_no_return │
    │ ---  ┆ ---            ┆ ---               ┆ ---          ┆ ---                │
    │ enum ┆ f64            ┆ f64               ┆ f64          ┆ bool               │
    ╞══════╪════════════════╪═══════════════════╪══════════════╪════════════════════╡
    │ 0    ┆ 0.0            ┆ 0.2               ┆ 0.8          ┆ false              │
    │ 1-30 ┆ 0.3            ┆ 0.5               ┆ 0.2          ┆ true               │
    │ 31+  ┆ 0.3            ┆ 0.0               ┆ 0.7          ┆ false              │
    └──────┴────────────────┴───────────────────┴──────────────┴────────────────────┘
    """
    names = transition_matrix.collect_schema().names()
    position = names.index("from_band")
    groups, bands = names[:position], names[position + 1:]
    order = pl.col("from_band").cast(pl.String).cast(pl.Enum(bands))
    index = order.to_physical()
    total = pl.sum_horizontal(bands)
    # Cells are summed on the side of the diagonal where they lie; a null total leaves null rates.
    def share(side: Callable[[pl.Expr, int], pl.Expr]) -> pl.Expr:
        return pl.when(total > 0).then(pl.sum_horizontal(
            pl.when(side(index, j)).then(pl.col(band)).otherwise(0) for j, band in enumerate(bands)) / total)
    back, forward, milling = (
        share(lambda i, j: i > j).alias("roll_back_rate"),
        share(lambda i, j: i < j).alias("roll_forward_rate"),
        share(lambda i, j: i == j).alias("milling_rate"),
    )
    return (
        transition_matrix.select(*groups, order.alias("band"), back, forward, milling)
        .with_columns(
            point_of_no_return=(
                (pl.col("roll_forward_rate") >= min_roll_forward_rate)
                & (pl.col("roll_forward_rate") > pl.col("roll_back_rate"))
                & (pl.col("roll_forward_rate") > pl.col("milling_rate"))
            ).fill_null(False)
        )
        .select(*groups, "band", "roll_back_rate", "roll_forward_rate", "milling_rate", "point_of_no_return")
    )


@roll_rate_table.register
def _roll_rate_table_frame(
    transition_matrix: PolarsDataFrame,
    min_roll_forward_rate: int | float = 0.5,
) -> PolarsDataFrame:
    return roll_rate_table(transition_matrix.lazy(), min_roll_forward_rate).collect()


@roll_rate_table.register
def _roll_rate_table_pandas(
    transition_matrix: PandasDataFrame,
    min_roll_forward_rate: int | float = 0.5,
) -> PandasDataFrame:
    # Band labels may look numeric, so keep the column names as they are.
    return _roll_rate_table_frame(pl.from_pandas(transition_matrix), min_roll_forward_rate).to_pandas()
