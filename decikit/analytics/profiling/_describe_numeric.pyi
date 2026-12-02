from collections.abc import Sequence
from typing import overload

from decikit.analytics._base_stub import BaseStub
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

class _DescribeNumeric(BaseStub):
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        special_values: Sequence[int | float] | None = None,
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        special_values: Sequence[int | float] | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        special_values: Sequence[int | float] | None = None,
    ) -> PandasDataFrame: ...

describe_numeric: _DescribeNumeric
