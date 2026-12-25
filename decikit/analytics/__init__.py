"""Analytics functions for model development, by modelling stage: `from decikit.analytics import gini`."""
from .binning import (
    BinningMethod,
    ManualBinning,
    OptimalBinning,
    QuantileBinning,
    apply_bins,
    bin_table,
    fit_bins,
)
from .featurisation import Ratio, WindowFeature, ratio_pairs, window_features
from .lending import instalment, principal, tiered_fee
from .metrics import gini, iv, psi, psi_table, roc_auc
from .profiling import describe_categorical, describe_numeric
from .sampling import filter_month_end
from .scoring import apply_scorecard, credit_score, points, probability_default, scorecard
from .selection import correlation_clusters, feature_scores, select_by_gini, select_by_iv, select_by_psi
from .target import cohort, maturity_table, roll_rate_table, target_default, transition_matrix

__all__ = [
    # profiling
    "describe_categorical", "describe_numeric",
    # sampling
    "filter_month_end",
    # target
    "cohort", "maturity_table", "roll_rate_table", "target_default", "transition_matrix",
    # featurisation
    "Ratio", "WindowFeature", "ratio_pairs", "window_features",
    # selection
    "correlation_clusters", "feature_scores", "select_by_gini", "select_by_iv", "select_by_psi",
    # binning
    "BinningMethod", "ManualBinning", "OptimalBinning", "QuantileBinning", "apply_bins", "bin_table", "fit_bins",
    # scoring
    "apply_scorecard", "credit_score", "points", "probability_default", "scorecard",
    # lending
    "instalment", "principal", "tiered_fee",
    # metrics
    "gini", "iv", "psi", "psi_table", "roc_auc",
]
