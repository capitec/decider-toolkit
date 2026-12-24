from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from decikit.types.bins import Category


@dataclass(frozen=True, slots=True)
class ManualBinning:
    """
    Method object for user-defined cuts or categorical groups, used for overrides.

    Parameters
    ----------
    cuts : list[float] | list[list[Category]]
        Interior cut points for a numeric feature, or a list of level groups for a
        categorical one (a group is one level or a list of levels). A level is text, or
        ``True`` or ``False`` for a Boolean feature; a number, which matches neither,
        raises a ``TypeError``.
    labels : list[str] | None, default=None
        Label per bin, in order, without the special and missing bins. Defaults to
        interval labels such as ``(25, 40]``, or the levels of a group joined by
        ``", "``.

    Notes
    -----
    Changed from Credit Crate: replaces ``CPBinningConfig.user_splits_fixed``; a
    fixed binning is its own method rather than a solver option.

    Examples
    --------
    >>> import polars as pl
    >>> fit_bins(pl.Series("age", [22, 31, 45]), method=ManualBinning([25, 40], labels=["young", "mid", "old"])).labels
    ('young', 'mid', 'old', 'missing')
    """

    cuts: Sequence[float] | Sequence[Category | Sequence[Category]]
    labels: Sequence[str] | None = None

    def _cuts(self, values: pl.Series, target: pl.Series | None, weight: pl.Series | None) -> list[float]:
        if any(not isinstance(c, (int, float)) or isinstance(c, bool) for c in self.cuts):
            raise TypeError(f"{values.name!r} is numeric; ManualBinning needs numeric cuts for it, not {list(self.cuts)!r}")
        return [c for c in self.cuts if isinstance(c, (int, float))]

    def _groups(self, levels: pl.Series, target: pl.Series | None, weight: pl.Series | None) -> list:
        return list(self.cuts)
