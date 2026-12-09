"""The stateless observer: a record's per-column state read from a paused runner's `State`."""
import json

import pytest
import polars as pl

from decikit._tooling.bridge.observer import observe, snapshot
from decikit.pipeline._engine.run import InterpretedEngine
from decikit.pipeline.steps import flow


def disposable_income(net_income: float, expenses: float) -> float:
    return net_income - expenses


def affordability_ratio(disposable_income: float, instalment: float) -> float:
    return disposable_income / instalment


pipeline = flow(disposable_income, affordability_ratio)

FRAME = pl.DataFrame({
    "net_income": [9200.0, 4100.0, 15000.0],
    "expenses":   [3100.0, 1500.0,  6000.0],
    "instalment": [1200.0,  800.0,  2500.0],
})


def columns(result):
    return {c["name"]: c for c in result["columns"]}


def test_an_input_column_is_set_and_written_by_input():
    exe = InterpretedEngine().bind(pipeline)
    state, _ = exe.prepare(FRAME)
    col = columns(snapshot(state, row=0))["net_income"]
    assert col["set"] is True
    assert col["writtenBy"] == "input"
    assert col["value"] == 9200.0
    assert col["history"] == [{"step": "input", "value": 9200.0}]


def test_a_not_yet_produced_column_is_unset():
    exe = InterpretedEngine().bind(pipeline)
    state, run = exe.prepare(FRAME)
    gen = exe.runner.iterate(exe.plan, state, run)
    next(gen)                       # before the flow
    next(gen)                       # before disposable_income
    col = columns(snapshot(state, row=0))["disposable_income"]
    assert col["set"] is False
    assert col["value"] is None
    assert col["versions"] == 0
    assert col["history"] == []
    gen.close()


def test_after_a_full_run_every_produced_column_is_set():
    exe = InterpretedEngine().bind(pipeline)
    state, run = exe.prepare(FRAME)
    for _ in exe.runner.iterate(exe.plan, state, run):
        pass
    cols = columns(snapshot(state, row=0))
    assert cols["disposable_income"]["set"] is True
    assert cols["disposable_income"]["value"] == 6100.0
    assert cols["disposable_income"]["writtenBy"] == "disposable_income"
    assert cols["affordability_ratio"]["value"] == 6100.0 / 1200.0
    assert cols["affordability_ratio"]["writtenBy"] == "affordability_ratio"
    assert cols["affordability_ratio"]["history"][-1] == {"step": "affordability_ratio", "value": 6100.0 / 1200.0}
    assert cols["affordability_ratio"]["versions"] == 1
    assert cols["affordability_ratio"]["dtype"] == "Float64"


def test_depth_truncates_history():
    exe = InterpretedEngine().bind(pipeline)
    state, run = exe.prepare(FRAME)
    for _ in exe.runner.iterate(exe.plan, state, run):
        pass
    shallow = columns(snapshot(state, row=0, depth=0))["disposable_income"]
    assert shallow["history"] == []
    assert shallow["value"] == 6100.0


def test_observe_returns_json_and_is_empty_outside_a_runner_frame():
    result = json.loads(observe())
    assert result["columns"] == []
    assert result["node"] is None


def test_non_finite_values_stay_valid_json():
    import numpy as np

    exe = InterpretedEngine().bind(pipeline)
    state, run = exe.prepare(FRAME)
    for _ in exe.runner.iterate(exe.plan, state, run):
        pass
    neg_inf = next(v for v in state.plan.versions if v.name == "disposable_income")
    state.write(neg_inf, np.array([-np.inf, 0.0, 0.0]))
    col = columns(snapshot(state, row=0))["disposable_income"]
    assert col["value"] == "-Infinity"
    text = json.dumps(snapshot(state, row=0), default=str)
    assert json.loads(text, parse_constant=lambda t: pytest.fail(f"bare {t}"))["row"] == 0


def test_observe_inside_a_step_names_the_running_node_and_sees_its_inputs():
    seen = []

    def probe(net_income: float) -> float:
        seen.append(json.loads(observe()))
        return net_income

    InterpretedEngine().bind(flow(probe)).run(FRAME)
    assert seen[0]["node"].endswith("probe")
    assert columns(seen[0])["net_income"]["value"] == 9200.0
    assert columns(seen[0])["probe"]["set"] is False
