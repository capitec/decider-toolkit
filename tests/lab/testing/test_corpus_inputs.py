import polars as pl

from decikit.lab import checks
from decikit.lab.testing import corpus
from decikit.pipeline.steps import flow, frame_step, step


@step(output="y")
def double(x: float) -> float:
    return x * 2


@frame_step
def opaque(df: pl.DataFrame) -> pl.DataFrame:
    return df


def test_corpus_of_a_flow_with_an_opaque_frame_step():
    assert list(corpus(flow(double, opaque, name="term"))["single"].columns) == ["x", "case"]


def test_crash_probe_runs_on_a_flow_with_an_opaque_frame_step():
    assert not checks.run(flow(double, opaque, name="term"), ["crash_probe"]).findings
