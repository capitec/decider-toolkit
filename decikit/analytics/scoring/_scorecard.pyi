from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping

from decikit.types.bins import FeatureBins, Scorecard

class _Scorecard(BaseStub):
    def __call__(
        self,
        bins: Mapping[str, FeatureBins],
        coefficients: Mapping[str, float],
        intercept: float,
        pdo: float = 20,
        base_score: float = 660,
        base_odds: float = 15,
    ) -> Scorecard: ...

scorecard: _Scorecard
