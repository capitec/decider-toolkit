from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping, Sequence
from typing import Literal, overload

from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

FrameLike = PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
ColumnLike = str | PolarsSeries | PandasSeries

class _SelectByGini(BaseStub):
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        target: ColumnLike,
        min_gini: int | float = 0.05,
        max_gini: int | float | None = None,
        keep: Sequence[str] | None = None,
        weight: ColumnLike | None = None,
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        target: ColumnLike,
        min_gini: int | float = 0.05,
        max_gini: int | float | None = None,
        keep: Sequence[str] | None = None,
        weight: ColumnLike | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        target: ColumnLike,
        min_gini: int | float = 0.05,
        max_gini: int | float | None = None,
        keep: Sequence[str] | None = None,
        weight: ColumnLike | None = None,
    ) -> PandasDataFrame: ...

select_by_gini: _SelectByGini
