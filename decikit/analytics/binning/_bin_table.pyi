from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping, Sequence
from typing import overload

from decikit.types.bins import Bins
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

LAPLACE_ADJUSTMENT: float

BinsLike = Bins | Sequence[int | float]

class _BinTable(BaseStub):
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
        bins: Mapping[str, Bins],
        weight: str | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        feature: PandasDataFrame,
        target: str,
        bins: Mapping[str, Bins],
        weight: str | None = None,
    ) -> PandasDataFrame: ...

bin_table: _BinTable
