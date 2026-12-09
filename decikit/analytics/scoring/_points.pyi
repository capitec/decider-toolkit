from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping
from typing import Any, overload

from decikit.pipeline.steps.scorecard import PointsStep
from decikit.types.bins import NanHandling, ScoredBins

class _Points(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        scorecard: ScoredBins | Mapping[str, ScoredBins],
        output_name: str = "score",
        nan_handling: NanHandling = "missing",
    ) -> PointsStep: ...
    @overload
    def __call__(
        self,
        scorecard: Mapping[str, ScoredBins],
        record: Mapping[str, Any],
        nan_handling: NanHandling = "missing",
    ) -> float: ...
    @overload
    def __call__(
        self,
        scorecard: ScoredBins,
        record: float | int | str | None,
        nan_handling: NanHandling = "missing",
    ) -> float: ...

points: _Points
