from decikit.analytics._base_stub import BaseStub
from typing import overload

from decikit.types.bins import NanHandling, Scorecard
from decikit.types.data_frame import PandasDataFrame, PolarsDataFrame, PolarsLazyFrame

class _ApplyScorecard(BaseStub):
    @overload
    def __call__(
        self,
        data: PolarsLazyFrame,
        /,
        scorecard: Scorecard,
        only_total: bool = False,
        nan_handling: NanHandling = "missing",
    ) -> PolarsLazyFrame: ...
    @overload
    def __call__(
        self,
        data: PolarsDataFrame,
        /,
        scorecard: Scorecard,
        only_total: bool = False,
        nan_handling: NanHandling = "missing",
    ) -> PolarsDataFrame: ...
    @overload
    def __call__(
        self,
        data: PandasDataFrame,
        /,
        scorecard: Scorecard,
        only_total: bool = False,
        nan_handling: NanHandling = "missing",
    ) -> PandasDataFrame: ...

apply_scorecard: _ApplyScorecard
