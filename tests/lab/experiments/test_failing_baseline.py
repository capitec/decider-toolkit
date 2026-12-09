import polars as pl

from decikit.lab.experiments import Experiment
from decikit.lab.experiments.metrics import Divergence, Histogram
from decikit.pipeline.steps import flow, step


@step(output="y")
def fragile(x: float) -> float:
    if x == 1.0:
        raise ValueError("bad row")
    return x * 2


def test_failing_baseline_returns_failed_with_baseline_metrics():
    exp = (Experiment("e", flow(fragile, name="p"))
           .scenario("fixed_input", overrides={"x": 5.0})
           .metric(Divergence(column="y"))
           .metric(Histogram(column="y")))

    result = exp.run(pl.DataFrame({"x": [1.0, 2.0]}))

    assert result.status.value == "failed"
    assert result.scenarios[0].error == "ValueError: bad row"


@step(output="y")
def fails_late(x: float) -> float:
    if x == 3.0:
        raise ValueError("bad row")
    return x * 2


def test_scenarios_cut_short_by_a_failing_baseline_are_skipped():
    exp = Experiment("e", flow(fragile, name="p"), batch_size=1).scenario("fixed_input", overrides={"x": 5.0})
    result = exp.run(pl.DataFrame({"x": [1.0, 2.0]}))

    assert [(s.name, s.status.value, s.records) for s in result.scenarios] == [
        ("baseline", "failed", 0), ("fixed_input", "skipped", 0)]


def test_a_scenario_that_ran_earlier_batches_before_the_baseline_failed_is_skipped():
    exp = Experiment("e", flow(fails_late, name="p"), batch_size=1).scenario("fixed_input", overrides={"x": 5.0})
    result = exp.run(pl.DataFrame({"x": [1.0, 3.0]}))

    assert result.status.value == "failed"
    assert [(s.name, s.status.value, s.records) for s in result.scenarios] == [
        ("baseline", "failed", 1), ("fixed_input", "skipped", 1)]
