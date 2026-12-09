"""A `typing_extensions.TypedDict` output is held to its fields like a `typing.TypedDict` one."""
from __future__ import annotations

import warnings

import pytest
import typing_extensions as te

from decikit.exceptions import FallbackWarning
from decikit.pipeline._engine.run import Engine
from decikit.pipeline.steps import flow


class Offer(te.TypedDict):
    v: float


def constant_text(x: float) -> Offer:
    return {"v": "high"}


@pytest.mark.parametrize("mode", ("interpreted", "stepped", "fused"))
def test_a_wrong_value_in_a_typing_extensions_typeddict_output_is_refused(mode):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FallbackWarning)
        exe = Engine.resolve(mode)().bind(flow(constant_text, name="p"))
    with pytest.raises(ValueError, match=r"step p/constant_text: output 'constant_text' row 0, field v.*'high'"):
        exe.run({"x": 1.0})
