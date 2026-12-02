from decikit.analytics._base_stub import BaseStub
from collections.abc import Sequence

from decikit.analytics.featurisation._ratio import Ratio

class _RatioPairs(BaseStub):
    def __call__(
        self,
        columns: Sequence[str],
        operations: Sequence[str] = ("sum", "mean"),
        windows: Sequence[str] = ("1mo", "3mo", "6mo"),
    ) -> list[Ratio]: ...

ratio_pairs: _RatioPairs
