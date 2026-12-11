from decikit.analytics._base_stub import BaseStub
from collections.abc import Sequence
from typing import overload

from decikit.analytics.binning._methods import BinningMethod
from decikit.types.bins import Bins, SpecialCode
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

class _FitBins(BaseStub):
    @overload
    def __call__(
        self,
        feature: PolarsSeries,
        target: PolarsSeries | None = None,
        method: BinningMethod = ...,
        special_values: Sequence[SpecialCode] | None = None,
        weight: PolarsSeries | None = None,
        *,
        parallel: bool = True,
    ) -> Bins: ...
    @overload
    def __call__(
        self,
        feature: PandasSeries,
        target: PandasSeries | None = None,
        method: BinningMethod = ...,
        special_values: Sequence[SpecialCode] | None = None,
        weight: PandasSeries | None = None,
        *,
        parallel: bool = True,
    ) -> Bins: ...
    @overload
    def __call__(
        self,
        feature: PolarsDataFrame | PolarsLazyFrame | PandasDataFrame,
        target: str | None = None,
        method: BinningMethod = ...,
        special_values: Sequence[SpecialCode] | None = None,
        weight: str | None = None,
        *,
        parallel: bool = True,
    ) -> Bins: ...

fit_bins: _FitBins
