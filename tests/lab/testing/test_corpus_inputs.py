import datetime as dt

import polars as pl
import pytest

from decikit.lab import checks
from decikit.lab.testing import corpus
from decikit.pipeline.steps import flow, frame_step, step


@step(output="y")
def double(x: float) -> float:
    return x * 2


@frame_step(reads=[], writes={})
def as_it_came(df: pl.DataFrame) -> pl.DataFrame:
    return df


def test_corpus_of_a_flow_with_a_frame_step():
    assert list(corpus(flow(double, as_it_came, name="term"))["single"].columns) == ["x", "case"]


def test_crash_probe_runs_on_a_flow_with_a_frame_step():
    report = checks.run(flow(double, as_it_came, name="term"), ["crash_probe"])
    assert not report.findings and not report.skipped


@step(output="age_days")
def age(opened: dt.date, today: dt.date) -> int:
    return (today - opened).days


@step(output="n")
def count(items: list[float]) -> int:
    return len(items)


def test_corpus_types_date_inputs_as_dates():
    assert corpus(flow(age, name="term"))["single"].schema["opened"] == pl.Date


@pytest.mark.parametrize("alias", ["crash_probe", "mode_divergence"])
def test_runtime_checks_are_quiet_on_a_flow_with_date_inputs(alias):
    assert not checks.run(flow(age, name="term"), [alias]).findings


@pytest.mark.parametrize("alias", ["crash_probe", "mode_divergence"])
def test_checks_skip_a_flow_with_an_input_the_corpus_cannot_type(alias):
    report = checks.run(flow(count, name="term"), [alias])
    assert not report.findings
    assert [s.check for s in report.skipped] == [alias]
    assert "'items'" in report.skipped[0].reason


def test_corpus_refuses_an_input_it_cannot_type():
    with pytest.raises(TypeError, match="no boundary values for input 'items'"):
        corpus(flow(count, name="term"))
