from decikit.analytics._base_stub import BaseStub
from collections.abc import Sequence
from typing import overload

from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsSeries

class _TransitionMatrix(BaseStub):
    @overload
    def __call__(
        self,
        arrears: PolarsSeries,
        account: PolarsSeries,
        observation_date: PolarsSeries,
        bands: Sequence[int | float],
        performance_window: str,
        group_by: Sequence[PolarsSeries] | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        arrears: PandasSeries,
        account: PandasSeries,
        observation_date: PandasSeries,
        bands: Sequence[int | float],
        performance_window: str,
        group_by: Sequence[PandasSeries] | None = None,
    ) -> PandasDataFrame: ...

transition_matrix: _TransitionMatrix
