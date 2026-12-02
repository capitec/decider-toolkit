from decikit.analytics._base_stub import BaseStub
from collections.abc import Callable
from typing import Any, overload

from decikit.pipeline._engine.params import InputRef, ParamSpec
from decikit.pipeline.steps._function import FunctionStep
from decikit.types.data_frame import Expr, PandasSeries, PolarsSeries



class _CreditScore(BaseStub):
    def bind(
        self,
        name: str | None = None,
        /,
        *,
        probability_default: InputRef | None = None,
        pdo: int | ParamSpec = 20,
        base_score: int | ParamSpec = 660,
        base_odds: int | ParamSpec = 15,
    ) -> FunctionStep: ...
    @overload
    def __call__(
        self,
        probability_default: float | None,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> int | None: ...
    @overload
    def __call__(
        self,
        probability_default: Expr,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> Expr: ...
    @overload
    def __call__(
        self,
        probability_default: PolarsSeries,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> PolarsSeries: ...
    @overload
    def __call__(
        self,
        probability_default: PandasSeries,
        pdo: int = 20,
        base_score: int = 660,
        base_odds: int = 15,
    ) -> PandasSeries: ...

credit_score: _CreditScore

