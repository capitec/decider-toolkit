from decikit.analytics._base_stub import BaseStub
from typing import Literal, overload

from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

CohortPeriod = Literal["month", "quarter", "year"]

class _Cohort(BaseStub):
    @overload
    def __call__(
        self,
        account: Expr,
        observation_date: Expr,
        open_date: Expr | None = None,
        period: CohortPeriod = "month",
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        account: PolarsSeries,
        observation_date: PolarsSeries,
        open_date: PolarsSeries | None = None,
        period: CohortPeriod = "month",
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        account: PandasSeries,
        observation_date: PandasSeries,
        open_date: PandasSeries | None = None,
        period: CohortPeriod = "month",
    ) -> PandasSeries: ...

cohort: _Cohort
