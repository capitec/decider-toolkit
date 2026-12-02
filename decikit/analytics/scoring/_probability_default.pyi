from decikit.analytics._base_stub import BaseStub
from typing import overload

from decikit.pipeline._engine.params import InputRef, ParamSpec
from decikit.pipeline.steps._function import FunctionStep
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries

MAX_LOG_ODDS: int

class _ProbabilityDefault(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        credit_score: InputRef | None = None,
        pdo: int | ParamSpec = 20,
        base_score: int | ParamSpec = 660,
        base_odds: int | ParamSpec = 15,
    ) -> FunctionStep: ...
    @overload
    def __call__(
        self,
        credit_score: int | float | None,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> float | None: ...
    @overload
    def __call__(
        self,
        credit_score: Expr,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        credit_score: PolarsSeries,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        credit_score: PandasSeries,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> PandasSeries: ...

probability_default: _ProbabilityDefault
