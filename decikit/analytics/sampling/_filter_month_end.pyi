from typing import overload

from decikit.analytics._base_stub import BaseStub
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

class _FilterMonthEnd(BaseStub):
    @overload
    def __call__(self, data: PolarsLazyFrame, observation_date: str, account: str) -> PolarsLazyFrame: ...
    @overload
    def __call__(self, data: PolarsDataFrame, observation_date: str, account: str) -> PolarsDataFrame: ...
    @overload
    def __call__(self, data: PandasDataFrame, observation_date: str, account: str) -> PandasDataFrame: ...

filter_month_end: _FilterMonthEnd
