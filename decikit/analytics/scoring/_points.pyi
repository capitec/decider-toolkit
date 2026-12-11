from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping
from typing import Any

from decikit.analytics.scoring._points_step import PointsStep
from decikit.types.bins import NanHandling, Scorecard

class _Points(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        scorecard: Scorecard,
        output_name: str = "score",
        nan_handling: NanHandling = "missing",
    ) -> PointsStep: ...
    def __call__(
        self,
        scorecard: Scorecard,
        record: Mapping[str, Any],
        nan_handling: NanHandling = "missing",
    ) -> float: ...

points: _Points
