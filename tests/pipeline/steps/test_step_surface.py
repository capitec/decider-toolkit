import polars as pl
import pytest

from decikit.pipeline._engine.run import Executable
from decikit.pipeline.steps import branch, dag, each, flow, frame_step, loop, optimise, step
from decikit.pipeline._engine.params import param
from decikit.exceptions import ParamsError
from decikit.lab.trace import Kind, TraceSink


def ratio(income: float, debt: float) -> float:
    return debt / income


def affordable(ratio: float, limit: float = param(0.4, ge=0.0, le=1.0)) -> bool:
    return ratio <= limit


pipeline = flow(ratio, affordable, name="afford")
df = pl.DataFrame({"income": [1000.0], "debt": [200.0]})


def test_compile_returns_an_executable_that_runs_a_record():
    exe = pipeline.compile("fused")
    assert isinstance(exe, Executable)
    assert exe.run({"income": 1000.0, "debt": 200.0})["affordable"] is True


def test_run_accepts_a_trace_sink():
    sink = TraceSink()
    pipeline.run(df, trace=sink)
    assert any(e.kind is Kind.STEP for e in sink.events())


def test_validate_accepts_a_good_document():
    result = pipeline.parameters().validate({"afford": {"affordable": {"limit": 0.9}}})
    assert result.errors == ()
    assert result.check() is result


def test_validate_reports_unknown_step_and_bad_value_without_running():
    schema = pipeline.parameters()
    assert "no step with params" in schema.validate({"afford": {"nope": {"limit": 0.9}}}).errors[0]
    result = schema.validate({"afford": {"affordable": {"limit": 7.0}}})
    assert "afford/affordable" in result.errors[0]
    with pytest.raises(ParamsError):
        result.check()


def test_function_step_compiles_and_with_defaults_still_redefaults_params():
    one = step(affordable)
    assert one.compile("fused").run({"ratio": 0.5})["affordable"] is False
    assert one.with_defaults(limit=0.9).compile().run({"ratio": 0.5})["affordable"] is True


def _positive(debt: float) -> bool:
    return debt > 0.0


def _count(debt: float) -> int:
    return 2


def _score(index: int) -> float:
    return float(index)


every_step = {
    "function": lambda: step(ratio),
    "frame": lambda: frame_step(lambda df: df, name="noop", reads=[], writes={}),
    "sequence": lambda: pipeline,
    "dag": lambda: dag(ratio, affordable, name="afford"),
    "branch": lambda: branch(_positive, ratio, modifies=["ratio"], name="by_debt"),
    "loop": lambda: loop(_positive, step(ratio, output="debt"), carries=["debt"], max_iterations=3, name="repay"),
    "each": lambda: each("loans", flow(ratio, name="loan"), name="loans"),
    "optimise": lambda: optimise(step(_count, output="count"), flow(step(_score, output="score"), name="evaluate"), max_candidates=4,
                                 name="best"),
}


@pytest.mark.parametrize("kind", every_step)
def test_every_step_has_the_shared_fields(kind):
    s = every_step[kind]()
    assert s.kind == kind
    assert (s.id, tuple(s.suppress_checks), s.reads, s.writes) == (None, (), (), ())
    assert s.named("renamed").name == "renamed"
