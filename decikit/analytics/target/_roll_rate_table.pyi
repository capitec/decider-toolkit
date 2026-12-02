from decikit.analytics._base_stub import BaseStub
from typing import overload

from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

class _RollRateTable(BaseStub):
    @overload
    def __call__(
        self,
        transition_matrix: PolarsLazyFrame,
        min_roll_forward_rate: int | float = 0.5,
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        transition_matrix: PolarsDataFrame,
        min_roll_forward_rate: int | float = 0.5,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        transition_matrix: PandasDataFrame,
        min_roll_forward_rate: int | float = 0.5,
    ) -> PandasDataFrame: ...

roll_rate_table: _RollRateTable
