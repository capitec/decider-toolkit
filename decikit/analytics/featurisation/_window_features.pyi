from decikit.analytics._base_stub import BaseStub
from collections.abc import Sequence
from typing import overload

from decikit.analytics.featurisation._ratio import Ratio
from decikit.analytics.featurisation._window_feature import WindowFeature
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

class _WindowFeatures(BaseStub):
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        features: Sequence[WindowFeature | Ratio],
        observation_date: str,
        account: str | None = None,
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        features: Sequence[WindowFeature | Ratio],
        observation_date: str,
        account: str | None = None,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        features: Sequence[WindowFeature | Ratio],
        observation_date: str,
        account: str | None = None,
    ) -> PandasDataFrame: ...

window_features: _WindowFeatures
