from decikit.analytics._base_stub import BaseStub
from typing import overload

from decikit.pipeline._engine.params import InputRef, ParamSpec
from decikit.pipeline.steps._function import FunctionStep
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries


class _Principal(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        instalment: InputRef | None = None,
        annual_rate: InputRef | None = None,
        term: InputRef | None = None,
        monthly_fee: InputRef | None = None,
        insurance_rate: InputRef | None = None,
        broken_period_days: InputRef | None = None,
        capitalised_fee: InputRef | None = None,
        periods_per_year: float | ParamSpec = 12.0,
        decimals: int | ParamSpec = 2,
    ) -> FunctionStep: ...
    @overload
    def __call__(
        self,
        instalment: float | None,
        annual_rate: float,
        term: int,
        monthly_fee: float = 0.0,
        insurance_rate: float = 0.0,
        broken_period_days: float = 0.0,
        capitalised_fee: float = 0.0,
        periods_per_year: float = 12.0,
        decimals: int = 2,
    ) -> float: ...
    @overload
    def __call__(
        self,
        instalment: Expr,
        annual_rate: Expr | float,
        term: Expr | int,
        monthly_fee: Expr | float = 0.0,
        insurance_rate: Expr | float = 0.0,
        broken_period_days: Expr | float = 0.0,
        capitalised_fee: Expr | float = 0.0,
        periods_per_year: float = 12.0,
        decimals: int = 2,
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        instalment: PolarsSeries,
        annual_rate: PolarsSeries | float,
        term: PolarsSeries | int,
        monthly_fee: PolarsSeries | float = 0.0,
        insurance_rate: PolarsSeries | float = 0.0,
        broken_period_days: PolarsSeries | float = 0.0,
        capitalised_fee: PolarsSeries | float = 0.0,
        periods_per_year: float = 12.0,
        decimals: int = 2,
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        instalment: PandasSeries,
        annual_rate: PandasSeries | float,
        term: PandasSeries | int,
        monthly_fee: PandasSeries | float = 0.0,
        insurance_rate: PandasSeries | float = 0.0,
        broken_period_days: PandasSeries | float = 0.0,
        capitalised_fee: PandasSeries | float = 0.0,
        periods_per_year: float = 12.0,
        decimals: int = 2,
    ) -> PandasSeries: ...

principal: _Principal
