from decikit.analytics._base_stub import BaseStub
from typing import Literal, overload

from decikit.pipeline.steps.scorecard import BinsStep
from decikit.types.bins import Bins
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
    ) -> BinsStep: ...
    @overload
    def __call__(
        self,
        feature: float | int | str | None,
        bins: Bins,
        to: To = "woe",
    ) -> float | int | str | None: ...
    @overload
    def __call__(
        self,
        feature: Expr,
        bins: Bins,
        to: To = "woe",
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        feature: PolarsSeries,
        bins: Bins,
        to: To = "woe",
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        feature: PandasSeries,
        bins: Bins,
        to: To = "woe",
    ) -> PandasSeries: ...

apply_bins: _ApplyBins
