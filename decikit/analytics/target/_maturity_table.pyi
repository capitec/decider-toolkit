from decikit.analytics._base_stub import BaseStub
from collections.abc import Sequence
from typing import overload

from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsSeries

class _MaturityTable(BaseStub):
    @overload
    def __call__(
        self,
        default_flag: PolarsSeries,
        account: PolarsSeries,
        observation_date: PolarsSeries,
        open_date: PolarsSeries | None = None,
        group_by: Sequence[PolarsSeries] | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        default_flag: PandasSeries,
        account: PandasSeries,
        observation_date: PandasSeries,
        open_date: PandasSeries | None = None,
        group_by: Sequence[PandasSeries] | None = None,
    ) -> PandasDataFrame: ...

maturity_table: _MaturityTable
