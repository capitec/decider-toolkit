from decikit.analytics._base_stub import BaseStub
from collections.abc import Sequence
from typing import overload

from decikit.types.bins import FeatureBins
from decikit.types.data_frame import PandasSeries, PolarsSeries

class _Iv(BaseStub):
    @overload
    def __call__(
        self,
        feature: PolarsSeries,
        target: PolarsSeries,
        bins: FeatureBins | Sequence[int | float],
        weight: PolarsSeries | None = None,
    ) -> float: ...
    @overload
    def __call__(
        self,
        feature: PandasSeries,
        target: PandasSeries,
        bins: FeatureBins | Sequence[int | float],
        weight: PandasSeries | None = None,
    ) -> float: ...

iv: _Iv
