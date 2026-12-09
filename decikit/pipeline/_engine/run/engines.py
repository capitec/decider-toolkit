from __future__ import annotations

from abc import abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
import warnings
from typing import TYPE_CHECKING, Any, Iterator, Literal

from pydantic import ConfigDict, model_validator

from decikit.exceptions import EngineError, HiddenStateWarning
from decikit.pipeline._engine.compile import hidden_state
from decikit.pipeline._engine.run.engine import Executable
from decikit.pipeline._engine.run.runners import FusedRunner, InterpretedRunner, Runner, SteppedRunner
from decikit.pipeline._engine.wiring import Plan, resolve
from decikit.pipeline.registry import BaseRegistryModule

if TYPE_CHECKING:
    from decikit.pipeline._engine.polars.host import PolarsExecutable


class Engine(BaseRegistryModule, root=True, group="engines"):
    """Turns a step (or its IR) into an `Executable`: a settings document, named by its `type` tag.

    The built-in tags are `"interpreted"`, `"stepped"` and `"fused"`; an
    installed package adds an engine as an entry point in `decikit.engines`.
    `Engine.resolve(tag)` gives the class, and `pipeline.compile(tag)` or
    `pipeline.compile(instance)` binds one.

    Attributes
    ----------
    params_validation : Literal["eager", "lazy"]
        `"eager"` validates every node's params when a
        params document is first seen and raises on any invalid one;
        `"lazy"` validates a node the first time it runs, so an invalid
        param in a node no row reaches never fails a run.

    Examples
    --------
    ```python
    exe = Engine.resolve("fused")(params_validation="lazy").bind(pipeline)
    out = exe.run(df, params={"term": {"cap_by_income": {"cap": 36.0}}})
    ```
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    params_validation: Literal["eager", "lazy"] = "eager"

    @abstractmethod
    def bind(self, step_or_ir: Any) -> Executable:
        """An `Executable` running `step_or_ir`: a step, a plain function or an IR node.

        Examples
        --------
        ```python
        exe = FusedEngine().bind(pipeline)
        ```
        """


class NumbaEngine(Engine):
    """An engine that runs the plan through the numba driver; a subclass supplies the runner.

    Attributes
    ----------
    strict_compile : bool
        on the stepped and fused engines, a step that would
        run in Python raises instead of running, a step of a kernel numba
        refuses at launch included; mark the ones you accept
        `@allow_fallback`. On every engine, a step reading hidden state
        raises at `bind`.

    Examples
    --------
    ```python
    class MyEngine(NumbaEngine):
        type: Literal["mine"] = "mine"

        def _runner(self):
            return MyRunner(strict=self.strict_compile)
    ```
    """

    strict_compile: bool = False

    @abstractmethod
    def _runner(self) -> Runner: ...

    def bind(self, step_or_ir: Any) -> Executable:
        exe = Executable(resolve(step_or_ir), self._runner(), self.params_validation == "lazy", step_or_ir,
                         engine=self)
        warn_hidden_state(exe.plan, strict=self.strict_compile)
        return exe


class InterpretedEngine(NumbaEngine):
    """Plain Python, step by step; a session pauses at every node and inside trees.

    Examples
    --------
    ```python
    pipeline.compile("interpreted").run(df)
    ```
    """

    type: Literal["interpreted"] = "interpreted"

    def _runner(self) -> Runner:
        return InterpretedRunner()


class SteppedEngine(NumbaEngine):
    """One numba kernel per step; a session pauses at every node.

    Examples
    --------
    ```python
    pipeline.session(df, engine="stepped")
    ```
    """

    type: Literal["stepped"] = "stepped"

    def _runner(self) -> Runner:
        return SteppedRunner(strict=self.strict_compile)


class FusedEngine(NumbaEngine):
    """One numba kernel per run of scalar steps: the production engine, and what serving runs by default.

    Examples
    --------
    ```python
    pipeline.compile(FusedEngine(strict_compile=True)).run({"income": 1000.0, "debt": 200.0})
    ```
    """

    type: Literal["fused"] = "fused"

    def _runner(self) -> Runner:
        return FusedRunner(strict=self.strict_compile)


class PolarsEngine(Engine):
    """Runs a pipeline as a polars `LazyFrame` plan: collect it, stream it or sink it.

    Every step still runs on the fused engine, on each batch polars hands it;
    a frame step sees the whole frame, so the stream breaks there. A dict
    record runs on `segments` directly.

    Attributes
    ----------
    segments : FusedEngine
        the fused engine that runs every batch and every record;
        set `strict_compile` on it.
    params_validation : Literal["eager", "lazy"]
        must equal `segments.params_validation`, which
        validates the document, so set both to change it.

    Examples
    --------
    ```python
    exe = pipeline.compile("polars")
    exe.run(pl.scan_parquet("applications.parquet")).sink_parquet("decisions.parquet")
    PolarsEngine(segments=FusedEngine(strict_compile=True)).bind(pipeline)
    ```
    """

    type: Literal["polars"] = "polars"
    segments: FusedEngine = FusedEngine()

    @model_validator(mode="after")
    def _one_params_validation(self) -> PolarsEngine:
        if self.params_validation != self.segments.params_validation:
            raise ValueError(
                f"params_validation is {self.params_validation!r} on the polars engine but "
                f"{self.segments.params_validation!r} on its segments, which validate the document; set both "
                f"the same, e.g. PolarsEngine(params_validation='lazy', segments=FusedEngine(params_validation='lazy'))")
        return self

    def bind(self, step_or_ir: Any) -> PolarsExecutable:
        # Here, not at the top: host.py imports the run package, which imports this module.
        from decikit.pipeline._engine.polars.host import PolarsExecutable

        return PolarsExecutable(step_or_ir, self.segments.bind, self)


_HIDDEN_ADVICE = (
    " decikit.lab.diff cannot compare an object, so a release check cannot tell \"unchanged\" from \"the limit "
    "doubled\", and numba cannot compile the step. Put the data in a config document or a "
    "ConfigurableStep/CustomFunction field and call a plain function, or use param()/param_table().")


def warn_hidden_state(plan: Plan, strict: bool = False) -> None:
    """Warn once per hidden object each scalar or row step of `plan` reads; with `strict`, raise instead."""
    for call in plan.calls:
        if call.node.kind == "frame":
            continue
        for name, _, type_name, site in hidden_state(call.node.fn):
            message = f"{call.node.origin.path} reads {type_name} `{name}` ({site}).{_HIDDEN_ADVICE}"
            if strict:
                raise EngineError(message)
            warnings.warn(message, HiddenStateWarning, stacklevel=3)


_FUSED = FusedEngine()
_default: ContextVar[Engine | None] = ContextVar("decikit_default_engine", default=None)


def default_engine() -> Engine:
    return _default.get() or _FUSED


def as_engine(which: str | Engine | None) -> Engine:
    if which is None:
        return default_engine()
    return Engine.resolve(which)() if isinstance(which, str) else which


@contextmanager
def engine(which: str | Engine) -> Iterator[None]:
    """Run every `pipeline.run(...)` and `pipeline.compile()` inside the block on `which`.

    `which` is an engine's tag (`"interpreted"`, `"stepped"`, `"fused"`) or an
    `Engine` instance. Outside any block the default is `FusedEngine()`. The
    setting is a context variable: it ends with the block (also on an
    exception) and an `asyncio` task started inside gets a copy.
    `asyncio.to_thread` sees the block; `loop.run_in_executor` and plain threads
    do not (unless the interpreter copies the context into new threads:
    free-threaded CPython, or `-X thread_inherit_context=1`, where a pool
    worker created inside the block keeps that engine after it ends); polars'
    own threads never do. For those, pass `engine=` to `run`, or wrap each
    task in `contextvars.copy_context().run`. Do not `yield` inside the block:
    the setting leaks out of the paused generator, and an async generator
    closed from another task raises `ValueError`.
    `pipeline.session(...)` opens interpreted whatever is set, and serving
    runs its own engine.

    Examples
    --------
    ```python
    with decikit.pipeline.engine("interpreted"):     # instant runs while editing
        pipeline.run(df)
    pipeline.run(df)                        # fused again
    ```
    """
    token = _default.set(as_engine(which))
    try:
        yield
    finally:
        _default.reset(token)
