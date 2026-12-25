from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True, slots=True)
class QuantileBinning:
    """
    Method object for equal-frequency bins.

    Breaks fall at evenly spaced quantiles of the feature, giving bins with roughly
    equal counts. The target is not used. A categorical feature gets one bin per level.

    Parameters
    ----------
    n_bins : int, default=10
        Number of bins. The result has at most ``n_bins - 1`` cut points, fewer when
        quantiles collapse to the same value.

    Notes
    -----
    Quantiles are taken at ``i / n_bins`` for ``i`` in ``1 .. n_bins - 1`` with
    Polars' ``"nearest"`` interpolation, so every cut is a value of the feature.
    Integers are kept as integers. With a ``weight`` the same rule runs over
    cumulative weight in units of the smallest weight, so only the weights' ratios
    matter: equal weights give the unweighted cuts, and row counts with a smallest of
    1 give the cuts of the rows they count. A weight of 0, or of at most a billionth
    of the largest, leaves the row out. A NaN, negative or infinite weight raises a
    ``ValueError``.

    Changed from Credit Crate: replaces ``find_bin_buckets(strategy="q_binning",
    bin_count=...)``, so ``fit_bins`` always takes a method object.

    Examples
    --------
    >>> import polars as pl
    >>> fit_bins(pl.Series("variable", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), method=QuantileBinning(5)).labels
    ('(-inf, 3]', '(3, 5]', '(5, 6]', '(6, 8]', '(8, inf]', 'missing')
    """

    n_bins: int = 10

    def __post_init__(self) -> None:
        if self.n_bins < 1:
            raise ValueError(f"n_bins must be at least 1, not {self.n_bins}")

    def _cuts(self, values: pl.Series, target: pl.Series | None, weight: pl.Series | None) -> list[float]:
        quantiles = [i / self.n_bins for i in range(1, self.n_bins)]
        if not quantiles or values.is_empty():
            return []
        if weight is None:
            cuts = [values.quantile(q, interpolation="nearest") for q in quantiles]
        else:
            # Polars' "nearest" takes the sorted value at position q * (n - 1) + 0.5, each row 1 wide. Weighted,
            # each row is its weight wide, in units of the smallest weight. A weight near 0 would shrink that unit
            # for every row, so it counts as 0.
            order = np.argsort(values.to_numpy(), kind="stable")
            sorted_values = values.to_numpy()[order]
            weights = weight.to_numpy()[order].astype(float)
            if not weights.any():
                return []
            weights[weights <= 1e-9 * weights.max()] = 0
            cumulative = np.cumsum(weights / weights[weights > 0].min())
            total = cumulative[-1]
            cuts = [sorted_values[min(np.searchsorted(cumulative, q * (total - 1) + 0.5, side="right"),
                                      len(cumulative) - 1)] for q in quantiles]
        cuts = [c for c in cuts if c is not None]
        if values.dtype.is_integer():
            cuts = [int(c) for c in cuts]
        return list(dict.fromkeys(cuts))

    def _groups(self, levels: pl.Series, target: pl.Series | None, weight: pl.Series | None) -> list[list]:
        return [[level] for level in levels.unique().sort().to_list()]
