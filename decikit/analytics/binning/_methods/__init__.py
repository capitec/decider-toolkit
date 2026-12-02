"""The binning methods `fit_bins` takes: each holds its own settings and finds the cuts (or groups) of one feature."""
from decikit.analytics.binning._methods._manual import ManualBinning
from decikit.analytics.binning._methods._optimal import OptimalBinning
from decikit.analytics.binning._methods._quantile import QuantileBinning

BinningMethod = QuantileBinning | ManualBinning | OptimalBinning
"""Any method object `fit_bins` accepts."""

__all__ = ["BinningMethod", "ManualBinning", "OptimalBinning", "QuantileBinning"]
