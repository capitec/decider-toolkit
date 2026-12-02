from decikit.analytics._base_stub import BaseStub
from typing import overload

from decikit.types.data_frame import PandasSeries, PolarsSeries

class _Gini(BaseStub):
    @overload
    def __call__(
        self,
        target: PolarsSeries,
        prediction: PolarsSeries,
        weight: PolarsSeries | None = None,
    ) -> float: ...
    @overload
    def __call__(
        self,
        target: PandasSeries,
        prediction: PandasSeries,
        weight: PandasSeries | None = None,
    ) -> float: ...

gini: _Gini
