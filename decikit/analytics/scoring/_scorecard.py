import math
from collections.abc import Mapping

from decikit._utils.function_dispatch import decikit_function
from decikit.types.bins import Bins, ScoredBin, ScoredBins


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function
def scorecard(
    bins: Mapping[str, Bins],
    coefficients: Mapping[str, float],
    intercept: float,
    pdo: float = 20,
    base_score: float = 660,
    base_odds: float = 15,
) -> dict[str, ScoredBins]:
    """
    Turn fitted bins, logistic regression coefficients and a scaling into a scorecard
    with points per variable and bin.

    The bridge from a statsmodels or scikit-learn fit on WOE-encoded features to a
    scorecard: each bin's points are its share of the score that ``credit_score``
    gives the model's predicted probability of default, so the points of one record
    sum to that score (before rounding).

    Parameters
    ----------
    bins : dict[str, Bins]
        Fitted bins per model feature, with every bin's WOE set (as ``fit_bins``
        returns them).
    coefficients : dict[str, float]
        Logistic regression coefficient per feature, from a model of the bad
        (target = 1) probability on the features' WOE.
    intercept : float
        Logistic regression intercept.
    pdo : float, default=20
        Points to double the odds.
    base_score : float, default=660
        Score at ``base_odds``.
    base_odds : float, default=15
        Good:bad odds at ``base_score``.

    Returns
    -------
    dict[str, ScoredBins]
        ScoredBins per variable, with each bin's WOE and points and the scaling they
        were scored with. ``ScoredBins.save`` writes the file a pipeline loads.

    Notes
    -----
    With ``factor = pdo / ln(2)``, ``offset = base_score - factor * ln(base_odds)`` and
    ``n`` model features, the points of bin ``j`` of feature ``i`` are:

    ```text
    points_ij = -(coefficient_i * woe_ij + intercept / n) * factor + offset / n
    ```

    WOE is ``ln(dist_good / dist_bad)``, so a model of the bad probability has
    negative coefficients and a higher WOE earns more points. Points are not rounded.
    A value in no bin (such as a category not seen when fitting) scores the points of
    a WOE of 0, the neutral value.

    Examples
    --------
    >>> bins = fit_binning(train, target="bad", features=["age", "income"])
    >>> woe = apply_binning(train, bins, to="woe")
    >>> model = LogisticRegression().fit(woe[["age", "income"]], train["bad"])
    >>> card = scorecard(bins, dict(zip(["age", "income"], model.coef_[0])), model.intercept_[0])
    >>> apply_scorecard(test, card)
    """
    unknown = sorted(set(coefficients) - set(bins))
    missing = sorted(set(bins) - set(coefficients))
    if unknown or missing:
        raise ValueError(f"bins and coefficients must name the same features; "
                         f"no bins for {unknown}, no coefficient for {missing}")
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    n = len(bins)

    def points(coefficient: float, woe: float) -> float:
        return -(coefficient * woe + intercept / n) * factor + offset / n

    card = {}
    for feature, feature_bins in bins.items():
        unfitted = [b.label for b in feature_bins.bins if b.woe is None]
        if unfitted:
            raise ValueError(f"bins {unfitted} of {feature!r} have no WOE; fit them with fit_bins(feature, target)")
        coefficient = float(coefficients[feature])
        card[feature] = ScoredBins(
            feature=feature_bins.feature or feature,
            closed=feature_bins.closed,
            bins=tuple(ScoredBin(**b.model_dump(exclude={"woe"}), woe=woe, points=points(coefficient, woe))
                       for b, woe in zip(feature_bins.bins, _woes(feature_bins))),
            pdo=pdo, base_score=base_score, base_odds=base_odds,
            default_points=points(coefficient, 0.0),
        )
    return card


# ----------------------------------------------------------------------------
# Core Functions
# ----------------------------------------------------------------------------


def _woes(bins: Bins) -> list[float]:
    return [0.0 if b.woe is None else b.woe for b in bins.bins]
