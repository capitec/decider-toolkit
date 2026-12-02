from decikit.analytics._base_stub import BaseStub
from typing import Literal, overload

from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

TargetDefinition = Literal["ever", "point_in_time"]

COLUMN_NAME: str

class _TargetDefault(BaseStub):
    @overload
    def __call__(
        self,
        default_flag: Expr,
        account: Expr,
        observation_date: Expr,
        performance_window: str,
        definition: TargetDefinition = "ever",
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        default_flag: PolarsSeries,
        account: PolarsSeries,
        observation_date: PolarsSeries,
        performance_window: str,
        definition: TargetDefinition = "ever",
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        default_flag: PandasSeries,
        account: PandasSeries,
        observation_date: PandasSeries,
        performance_window: str,
        definition: TargetDefinition = "ever",
    ) -> PandasSeries: ...

target_default: _TargetDefault
