from typing import overload

from decikit.analytics._base_stub import BaseStub
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

TOP_LEVELS: int

class _DescribeCategorical(BaseStub):
    @overload
    def __call__(self, data: PolarsLazyFrame) -> PolarsLazyFrame: ...
    @overload
    def __call__(self, data: PolarsDataFrame) -> PolarsDataFrame: ...
    @overload
    def __call__(self, data: PandasDataFrame) -> PandasDataFrame: ...

describe_categorical: _DescribeCategorical
