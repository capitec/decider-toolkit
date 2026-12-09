import typing as t

import polars as pl
import pytest

from decikit.lab.testing import assert_equivalent
from decikit.pipeline._engine.run import InterpretedEngine
from decikit.pipeline.steps import flow, step


class DropsOutput(InterpretedEngine):
    type: t.Literal["drops_output"] = "drops_output"

    def bind(self, s):
        exe = super().bind(s)

        class Proxy:
            def __getattr__(self, n):
                return getattr(exe, n)

            def run(self, data, params=None, trace=None):
                out = exe.run(data, params, trace)
                return {k: v for k, v in out.items() if k != "y"} if isinstance(out, dict) else out

        return Proxy()


@step(output="y")
def dbl(x: float) -> float:
    return x * 2


def test_a_record_run_that_drops_an_output_column_diverges():
    with pytest.raises(AssertionError, match="'y'"):
        assert_equivalent(flow(dbl, name="p"), pl.DataFrame({"x": [1.0, 2.0]}), engines=[DropsOutput()])
