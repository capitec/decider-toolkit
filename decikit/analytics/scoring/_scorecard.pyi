from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping

from decikit.types.bins import Bins, ScoredBins

class _Scorecard(BaseStub):
    def __call__(
        self,
        bins: Mapping[str, Bins],
        coefficients: Mapping[str, float],
        intercept: float,
        pdo: float = 20,
        base_score: float = 660,
        base_odds: float = 15,
    ) -> dict[str, ScoredBins]: ...

scorecard: _Scorecard
