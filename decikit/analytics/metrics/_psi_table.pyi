from decikit.analytics._base_stub import BaseStub
from typing import overload

from decikit.types.bins import FeatureBins
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsSeries

BinsLike = FeatureBins | list[int | float] | tuple[int | float, ...]

MIN_SHARE: float

class _PsiTable(BaseStub):
    @overload
    def __call__(
        self,
        baseline: PolarsSeries,
        current: PolarsSeries,
        bins: BinsLike | None = None,
        baseline_weight: PolarsSeries | None = None,
        current_weight: PolarsSeries | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        baseline: PandasSeries,
        current: PandasSeries,
        bins: BinsLike | None = None,
        baseline_weight: PandasSeries | None = None,
        current_weight: PandasSeries | None = None,
    ) -> PandasDataFrame: ...

psi_table: _PsiTable
