from collections.abc import Callable
from typing import Any


class BaseStub:
    __name__: str
    __qualname__: str
    def register(self, func: Callable[..., Any]) -> Callable[..., Any]: ...
    @property
    def overloads(self) -> tuple[Callable[..., Any], ...]: ...