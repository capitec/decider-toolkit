from dataclasses import dataclass

from decikit.analytics.featurisation._window_feature import WindowFeature


@dataclass(frozen=True, slots=True)
class Ratio:
    """
    One ratio feature: a numerator ``WindowFeature`` over a denominator one.

    Parameters
    ----------
    numerator : WindowFeature
        The feature divided.
    denominator : WindowFeature
        The feature divided by.

    Attributes
    ----------
    name : str
        The output column name, ``{numerator}__per__{denominator}``, for example
        ``total_assets_sum_3mo__per__total_liabilities_mean_6mo``.

    Notes
    -----
    The ratio is null where the denominator is zero or null, or where either window is
    not covered by the account's history. A ratio of ``Decimal`` columns is ``Float64``, not
    rounded to their scale.

    Changed from Credit Crate: no longer carries ``observation_date`` and ``group_by``,
    which are given once to ``window_features``. A zero denominator gives null, not
    ``inf``.

    Examples
    --------
    >>> Ratio(WindowFeature("turnover", "last", "1mo"), WindowFeature("turnover", "mean", "6mo")).name
    'turnover_last_1mo__per__turnover_mean_6mo'
    """

    numerator: WindowFeature
    denominator: WindowFeature

    @property
    def name(self) -> str:
        return f"{self.numerator.name}__per__{self.denominator.name}"
