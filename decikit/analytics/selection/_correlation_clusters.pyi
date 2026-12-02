from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping, Sequence
from typing import Literal, overload

from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

FrameLike = PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
ColumnLike = str | PolarsSeries | PandasSeries

class _CorrelationClusters(BaseStub):
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        min_correlation: int | float = 0.7,
        method: Literal["pearson", "spearman"] = "pearson",
        scores: Mapping[str, int | float] | None = None,
        weight: ColumnLike | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        min_correlation: int | float = 0.7,
        method: Literal["pearson", "spearman"] = "pearson",
        scores: Mapping[str, int | float] | None = None,
        weight: ColumnLike | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        min_correlation: int | float = 0.7,
        method: Literal["pearson", "spearman"] = "pearson",
        scores: Mapping[str, int | float] | None = None,
        weight: ColumnLike | None = None,
    ) -> PandasDataFrame: ...

correlation_clusters: _CorrelationClusters
