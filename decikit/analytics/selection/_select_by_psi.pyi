from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping, Sequence
from typing import Literal, overload

from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

FrameLike = PolarsLazyFrame | PolarsDataFrame | PandasDataFrame
ColumnLike = str | PolarsSeries | PandasSeries

class _SelectByPsi(BaseStub):
    @overload
    def __call__(
        self,
        baseline: PolarsLazyFrame,
        current: FrameLike,
        max_psi: int | float = 0.25,
        n_bins: int = 10,
        special_values: Sequence[SpecialCode] | None = None,
        keep: Sequence[str] | None = None,
        baseline_weight: str | None = None,
        current_weight: str | None = None,
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        baseline: PolarsDataFrame,
        current: FrameLike,
        max_psi: int | float = 0.25,
        n_bins: int = 10,
        special_values: Sequence[SpecialCode] | None = None,
        keep: Sequence[str] | None = None,
        baseline_weight: str | None = None,
        current_weight: str | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        baseline: PandasDataFrame,
        current: FrameLike,
        max_psi: int | float = 0.25,
        n_bins: int = 10,
        special_values: Sequence[SpecialCode] | None = None,
        keep: Sequence[str] | None = None,
        baseline_weight: str | None = None,
        current_weight: str | None = None,
    ) -> PandasDataFrame: ...

select_by_psi: _SelectByPsi
