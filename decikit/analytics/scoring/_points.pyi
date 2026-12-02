from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping
from typing import Any, overload

from decikit.pipeline.steps.scorecard import PointsStep
from decikit.types.bins import ScoredBins

class _Points(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        scorecard: ScoredBins | Mapping[str, ScoredBins],
        output_name: str = "score",
    ) -> PointsStep: ...
    @overload
    def __call__(
        self,
        scorecard: Mapping[str, ScoredBins],
        record: Mapping[str, Any],
    ) -> float: ...
    @overload
    def __call__(
        self,
        scorecard: ScoredBins,
        record: float | int | str | None,
    ) -> float: ...

points: _Points
