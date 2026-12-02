from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping, Sequence
from typing import Literal, overload

from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

FrameLike = PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
ColumnLike = str | PolarsSeries | PandasSeries

class _FeatureScores(BaseStub):
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        target: ColumnLike,
        baseline: FrameLike | None = None,
        current: FrameLike | None = None,
        n_bins: int = 10,
        special_values: Sequence[SpecialCode] | None = None,
        weight: ColumnLike | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        target: ColumnLike,
        baseline: FrameLike | None = None,
        current: FrameLike | None = None,
        n_bins: int = 10,
        special_values: Sequence[SpecialCode] | None = None,
        weight: ColumnLike | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        target: ColumnLike,
        baseline: FrameLike | None = None,
        current: FrameLike | None = None,
        n_bins: int = 10,
        special_values: Sequence[SpecialCode] | None = None,
        weight: ColumnLike | None = None,
    ) -> PandasDataFrame: ...

feature_scores: _FeatureScores
