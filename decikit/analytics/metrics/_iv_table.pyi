from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping, Sequence
from typing import overload

from decikit.types.bins import FeatureBins
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

LAPLACE_ADJUSTMENT: float

BinsLike = FeatureBins | Sequence[int | float]

class _IvTable(BaseStub):
    @overload
    def __call__(
        self,
        feature: PolarsSeries,
        target: PolarsSeries,
        bins: BinsLike,
        weight: PolarsSeries | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        feature: PandasSeries,
        target: PandasSeries,
        bins: BinsLike,
        weight: PandasSeries | None = None,
    ) -> PandasDataFrame: ...
    @overload
    def __call__(
        self,
        feature: PolarsDataFrame | PolarsLazyFrame,
        target: str,
        bins: Mapping[str, FeatureBins],
        weight: str | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        feature: PandasDataFrame,
        target: str,
        bins: Mapping[str, FeatureBins],
        weight: str | None = None,
    ) -> PandasDataFrame: ...

iv_table: _IvTable
