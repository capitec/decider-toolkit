import polars as pl

from decikit.lab.experiments import Experiment
from decikit.lab.experiments.metrics import ValueCounts
from decikit.pipeline.steps import flow, step


def test_value_counts_on_a_column_named_count():
    @step(output="count")
    def cnt(x: float) -> int:
        return int(x) % 2

    result = Experiment("vc", flow(cnt, name="p")).metric(ValueCounts(column="count")).run(
        pl.DataFrame({"x": [1.0, 2.0, 3.0]}))

    assert result.status.value == "completed"
    assert result.summaries["value_counts"]["baseline"].counts == {"1": 2, "0": 1}
