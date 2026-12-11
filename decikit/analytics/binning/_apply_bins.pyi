from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping
from typing import Literal, overload

from decikit.analytics.binning._bins_step import BinsStep
from decikit.types.bins import Bins, NanHandling
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

To = Literal["woe", "bin", "index"]
Value = float | int | str | None

class _ApplyBins(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        bins: Bins,
        to: Literal["woe", "index"] = "woe",
        nan_handling: NanHandling = "missing",
    ) -> BinsStep: ...
    @overload
    def __call__(
        self,
        data: Mapping[str, Value],
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> dict[str, Value]: ...
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> PandasDataFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsSeries,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        data: PandasSeries,
        bins: Bins,
        to: To = "woe",
        nan_handling: NanHandling = "missing",
    ) -> PandasSeries: ...

apply_bins: _ApplyBins
