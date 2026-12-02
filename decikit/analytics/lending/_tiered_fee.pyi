from decikit.analytics._base_stub import BaseStub
from typing import overload

from decikit.pipeline._engine.params import InputRef, ParamSpec
from decikit.pipeline.steps._function import FunctionStep
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries


class _TieredFee(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        amount: InputRef | None = None,
        bracket: InputRef | None = None,
        first_rate: InputRef | None = None,
        excess_rate: InputRef | None = None,
        cap: InputRef | None = None,
    ) -> FunctionStep: ...
    @overload
    def __call__(
        self,
        amount: float | None,
        bracket: float,
        first_rate: float,
        excess_rate: float,
        cap: float = ...,
    ) -> float: ...
    @overload
    def __call__(
        self,
        amount: Expr,
        bracket: Expr | float,
        first_rate: Expr | float,
        excess_rate: Expr | float,
        cap: Expr | float = ...,
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        amount: PolarsSeries,
        bracket: PolarsSeries | float,
        first_rate: PolarsSeries | float,
        excess_rate: PolarsSeries | float,
        cap: PolarsSeries | float = ...,
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        amount: PandasSeries,
        bracket: PandasSeries | float,
        first_rate: PandasSeries | float,
        excess_rate: PandasSeries | float,
        cap: PandasSeries | float = ...,
    ) -> PandasSeries: ...

tiered_fee: _TieredFee
