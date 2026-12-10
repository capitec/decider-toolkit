from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Iterator, Sequence

import polars as pl

from decikit.pipeline._engine.ir.origin import check_name

if TYPE_CHECKING:
    from typing import Self

    from decikit._utils.function_dispatch import Dispatcher
    from decikit.pipeline._engine.ir.context import IRContext
    from decikit.pipeline._engine.ir.nodes import IRNode
    from decikit.pipeline._engine.params.schema import ParamsSchema
    from decikit.pipeline._engine.run import Engine, Executable
    from decikit.pipeline._engine.debug import Session
    from decikit.pipeline.steps._sequential import SequentialStep


class Step(ABC):
    """Base of everything that can sit in a pipeline.

    Steps combine with `|` (in written order), `flow`, `dag`, `branch` and
    `loop`; a plain function converts automatically wherever a step is
    expected. Every step turns itself into IR through `to_ir`.

    Examples
    --------
    ```python
    pipeline = step(disposable_income) | ratio | affordable
    pipeline.parameters().defaults()
    ```
    """

    __slots__ = ("__weakref__",)

    kind: ClassVar[str]
    """What sort of step this is: "function", "frame", "sequence", "dag", "branch", "loop", "each", "optimise" or "configurable"."""

    # Every step has these; `DataclassStep` and `ConfigurableStep` declare them as fields.
    name: str | None
    id: str | None
    suppress_checks: tuple[str, ...] | list[str]
    reads: tuple[tuple[str, str], ...]
    writes: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.name is not None:
            check_name(self.name)

    @abstractmethod
    def to_ir(self, ctx: IRContext) -> IRNode:
        """This step's IR, placed under `ctx`. Name nodes with `ctx.origin(self)`."""

    def _replace(self, **changes: Any) -> Self:
        return dataclasses.replace(self, **changes)

    def __or__(self, other: Any) -> SequentialStep:
        from decikit.pipeline.steps._sequential import flow

        return flow(self, other)

    def __ror__(self, other: Any) -> SequentialStep:
        from decikit.pipeline.steps._sequential import flow

        return flow(other, self)

    def named(self, name: str) -> Self:
        """A copy of this step under another name, e.g. to place it twice.

        Examples
        --------
        ```python
        flow(cap, cap.named("cap_again"))
        ```
        """
        return self._replace(name=check_name(name))

    def relabel(self, *, reads: dict[str, str] | None = None, writes: dict[str, str] | None = None) -> Self:
        """A copy that reads and writes other names at its boundary.

        `reads` maps a name the step reads to the column it should read
        instead; `writes` maps a name it writes to the name to write. Names
        produced and consumed inside the step follow its writes. Relabels
        chain: a key may be the original name or the current one. A key the
        step doesn't read or write is an error.

        Examples
        --------
        ```python
        ratio.relabel(reads={"instalment": "monthly_instalment"}, writes={"ratio": "dti"})
        ratio.relabel(writes={"ratio": "dti"}).relabel(writes={"dti": "dti_pct"})  # writes dti_pct
        ```
        """
        from decikit.pipeline._engine.ir.context import IRContext
        from decikit.pipeline._engine.ir.nodes import CallNode, iter_nodes

        node = IRContext().build(self)
        calls = [n for n in iter_nodes(node) if isinstance(n, CallNode)]
        # Unknown lineage: any name may be real, so nothing can be checked.
        known_reads = None if any(c.inputs is None for c in calls) else node.interface()[0]
        known_writes = None if any(c.outputs is None for c in calls) else {o.name for c in calls for o in c.outputs}
        return self._replace(
            reads=_compose(self, "reads", self.reads, reads, known_reads),
            writes=_compose(self, "writes", self.writes, writes, known_writes),
        )

    def _with_fields(self, *, name: str | None = None, suppress_checks: Sequence[str] | None = None) -> Self:
        """A copy with the fields given set, as `Dispatcher.bind` takes them; `None` keeps a field."""
        made = self if name is None else self.named(name)
        if suppress_checks is not None:
            # A ConfigurableStep holds a list (it dumps to JSON), a dataclass step a tuple.
            made = made._replace(suppress_checks=type(self.suppress_checks)(suppress_checks))
        return made

    def parameters(self) -> ParamsSchema:
        """Every param this step needs, by node path, without running anything.

        Examples
        --------
        ```python
        pipeline.parameters().defaults()   # a complete params document of defaults
        ```
        """
        from decikit.pipeline._engine import to_ir
        from decikit.pipeline._engine.params.schema import parameters

        return parameters(to_ir(self))

    def walk(self) -> Iterator[tuple[str, Step]]:
        """Every named step as `(path, step)` pairs, parents first, in the order written.

        The paths are the ones a debug session breaks at and edits; branch arms,
        loop bodies and `each` items are included, anonymous flows are transparent.
        A step that builds steps of its own (`optimise`, a scorecard) is one entry.

        Examples
        --------
        ```python
        for path, s in pipeline.walk():
            print(path, type(s).__name__)
        ```
        """
        return _walk(self, "")

    def compile(self, engine: str | Engine | None = None) -> Executable:
        """Compile the pipeline once; call the returned `Executable` many times.

        `engine` is an engine's tag (`"interpreted"`, `"stepped"`, `"fused"`,
        or an installed engine's) or an `Engine` instance, e.g.
        `FusedEngine(strict_compile=True)`, which raises instead of falling back.
        `None` takes the default engine: fused, unless a `decikit.pipeline.engine(...)`
        block sets another.

        Examples
        --------
        ```python
        exe = pipeline.compile()
        exe.run({"income": 1000.0, "debt": 200.0})
        with decikit.pipeline.engine("interpreted"):
            pipeline.compile()        # interpreted
        ```
        """
        return _as_engine(engine).bind(self)

    def run(self, data: Any, params: Any = None, trace: Any = None, *, engine: str | Engine | None = None) -> Any:
        """Run the step over a polars frame or one record (a dict); `trace` is an optional `TraceSink`.

        A frame returns a frame and a dict returns a dict, as `Executable.run`.
        `engine` is a tag or an `Engine` instance, as for `compile`; `None`
        takes the default engine: fused, unless a `decikit.pipeline.engine(...)` block
        sets another. A `LazyFrame` with `engine=None` runs on the polars engine
        (the default's own settings when the default is a `PolarsEngine`), and returns a `LazyFrame` to collect, stream or
        sink; a numba engine named explicitly collects it first. Each call binds
        the pipeline again; for repeated runs, `compile` once instead.

        Examples
        --------
        ```python
        out = pipeline.run(df, params={"term": {"cap_by_income": {"cap": 36.0}}})   # fused
        with decikit.pipeline.engine("interpreted"):                                        # instant while editing
            out = pipeline.run(df)
        pipeline.run(df, engine="stepped")
        pipeline.run(pl.scan_parquet("in.parquet")).sink_parquet("out.parquet")   # polars
        ```
        """
        if engine is None and isinstance(data, pl.LazyFrame):
            default = _as_engine(None)
            engine = default if default.type == "polars" else "polars"
        return _as_engine(engine).bind(self).run(data, params, trace)

    def session(self, data: Any, params: Any = None, engine: str | Engine = "interpreted") -> Session:
        """Open a debug `Session` over a polars frame.

        `engine` is a tag or an `Engine` instance, as for `compile`, but it
        does not follow the default engine: a session opens interpreted, which
        pauses at every node and inside trees, unless given another. `"fused"`
        pauses at kernel boundaries only. Pass an instance for its settings,
        e.g. `InterpretedEngine(params_validation="lazy")`.

        Examples
        --------
        ```python
        s = pipeline.session(df, engine="stepped")
        s.break_at("term/cap_by_income")
        s.resume()
        s.set("term_cap", 36.0)
        s.resume()
        s.output()
        ```
        """
        return _as_engine(engine).bind(self).session(data, params)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class DataclassStep(Step):
    """A `Step` as a frozen dataclass, declaring the fields every step shares once.

    The shared fields are keyword-only, so a subclass declares its own fields
    positionally, in any order, with or without defaults. `name` is required;
    a subclass where it is optional redeclares it, keyword-only.

    Examples
    --------
    ```python
    @dataclass(frozen=True, slots=True, eq=False)
    class Scaled(DataclassStep):
        column: str
        factor: float = 1.0

        def to_ir(self, ctx):
            ...

    Scaled("income", 2.0, name="doubled")
    ```
    """

    name: str
    id: str | None = None
    suppress_checks: tuple[str, ...] = ()
    # Relabels set by `relabel()`: (original, current) pairs, applied by `IRContext.build`.
    reads: tuple[tuple[str, str], ...] = ()
    writes: tuple[tuple[str, str], ...] = ()


class Bindable(ABC):
    """A step a `decikit_function` can make: its classmethod `bind` builds one from the decorated function.

    Inherit it alongside the step's own base and define `bind` with the step's
    own parameters after the function; `@decikit_function(bind=Cls.bind)` then
    makes `fn.bind(...)` call it. The step's name, a positional-only first
    argument of `fn.bind`, is not one of its parameters: `fn.bind` sets it on
    what it returns.

    Examples
    --------
    ```python
    class PointsStep(ConfigurableStep, Bindable):
        @classmethod
        def bind(cls, function, /, scorecard, *, output_name="score") -> PointsStep:
            return cls.from_bins(scorecard, output_name=output_name)

    @decikit_function(bind=PointsStep.bind)
    def points(scorecard: dict[str, ScoredBins], record: dict) -> float: ...

    points.bind("card", scorecard=age_bins)   # a PointsStep named "card"
    ```
    """

    __slots__ = ()

    @classmethod
    @abstractmethod
    def bind(cls, function: Dispatcher, /, *args: Any, **kwargs: Any) -> Self:
        """The step `function.bind(*args, **kwargs)` makes."""


def _as_engine(engine: str | Engine | None) -> Engine:
    from decikit.pipeline._engine.run.engines import as_engine

    return as_engine(engine)


# Fields through which a step holds its members.
MEMBER_FIELDS = ("steps", "condition", "arms", "body", "item")


def _walk(step: Step, parent: str) -> Iterator[tuple[str, Step]]:
    path = parent
    if step.name is not None:
        path = f"{parent}/{step.name}" if parent else step.name
        yield path, step
    for field in MEMBER_FIELDS:
        value = getattr(step, field, ())
        for member in value if isinstance(value, tuple) else (value,):
            if isinstance(member, Step):
                yield from _walk(member, path)


def _compose(step: Step, kind: str, old: tuple, new: dict | None, known: set[str] | None) -> tuple:
    from decikit.exceptions import WiringError
    from decikit._utils.suggest import hint

    mapping = dict(old)
    current = {v: k for k, v in mapping.items()}
    for key, target in (new or {}).items():
        if key not in current and key not in mapping and known is not None and key not in known:
            raise WiringError(
                f"{step.name or type(step).__name__}.relabel({kind}={{{key!r}: {target!r}}}): it {kind} no "
                f"{key!r}; it {kind} {sorted(known)}.{hint(key, known)}"
            )
        mapping[current.get(key, key)] = target
    return tuple(mapping.items())


def as_step(value: Any) -> Step:
    """`value` as a step: steps pass through, functions become `step(fn)`.

    Examples
    --------
    ```python
    as_step(ratio)  # FunctionStep(name="ratio", ...)
    ```
    """
    if isinstance(value, Step):
        return value
    if callable(value):
        from decikit.pipeline.steps._function import step

        return step(value)
    raise TypeError(f"{value!r} is not a step or a function")
