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
