from decikit.analytics._base_stub import BaseStub
from collections.abc import Mapping
from typing import overload

from decikit.types.bins import ScoredBins
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

class _ApplyScorecard(BaseStub):
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        /,
        scorecard: Mapping[str, ScoredBins],
        only_total: bool = False,
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        /,
        scorecard: Mapping[str, ScoredBins],
        only_total: bool = False,
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        /,
        scorecard: Mapping[str, ScoredBins],
        only_total: bool = False,
    ) -> PandasDataFrame: ...

apply_scorecard: _ApplyScorecard
