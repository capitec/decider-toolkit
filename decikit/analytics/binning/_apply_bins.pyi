from decikit.analytics._base_stub import BaseStub
from typing import Literal, overload

from decikit.pipeline.steps.scorecard import BinsStep
from decikit.types.bins import Bins, NanHandling
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

To = Literal["woe", "bin", "index"]

class _ApplyBins(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        bins: Bins,
        to: Literal["woe", "index"] = "woe",
        feature: str | None = None,
        nan_handling: NanHandling = "missing",
    ) -> BinsStep: ...
    @overload
    def __call__(
        self,
        feature: float | int | str | None,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> float | int | str | None: ...
    @overload
    def __call__(
        self,
        feature: Expr,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        feature: PolarsSeries,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        feature: PandasSeries,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> PandasSeries: ...

apply_bins: _ApplyBins
