from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

from decikit.exceptions import WiringError
from decikit.pipeline._engine.ir.decls import Input, Output
from decikit.pipeline._engine.ir.nodes import CallNode
from decikit.pipeline._engine.params import call_with_defaults, harvest
from decikit.pipeline.steps._base import DataclassStep

if TYPE_CHECKING:
    from decikit.pipeline._engine.ir.context import IRContext


@dataclass(frozen=True, slots=True, eq=False)
class FrameStep(DataclassStep):
    """A `DataFrame -> DataFrame` step (joins, filters, model calls). Build one with `frame_step()`.

    Still callable as the plain function, with `param()` defaults filled in.
    """

    __module__ = "decikit.pipeline.steps"
    kind = "frame"

    fn: Callable
    # (name, type) pairs.
    inputs: tuple[tuple[str, Any], ...]
    outputs: tuple[tuple[str, Any], ...]

    def __call__(self, df: Any, **params: Any) -> Any:
        return call_with_defaults(self.fn, df, **params)

    def to_ir(self, ctx: IRContext) -> CallNode:
        inputs = tuple(Input(n, t) for n, t in self.inputs)
        outputs = tuple(Output(n, t) for n, t in self.outputs)
        return CallNode(ctx.origin(self), "frame", self.fn, inputs, outputs, harvest(self.fn)[1])


def frame_step(
    fn: Callable | None = None,
    /,
    *,
    name: str | None = None,
    reads: list[str] | dict[str, Any] | None = None,
    writes: dict[str, Any] | None = None,
    id: str | None = None,
    suppress_checks: Sequence[str] = (),
) -> Any:
    """Make a `DataFrame -> DataFrame` function a step, directly or as a decorator.

    Arguments after the frame are `param()`s, set from the params document
    like a plain step's. Both `reads` and `writes` are required.

    Parameters
    ----------
    reads : list[str] | dict[str, Any]
        the columns it reads. A dict gives their types, as a plain step's
        annotations do: a served JSON request's ISO strings become `date`s
        where a type says so (`{"accounts": list[Account]}`, `Account` a
        TypedDict with a `date` field). A list of names is enough for columns
        that another step types.
    writes : dict[str, Any]
        the columns it adds or replaces, each with its type: a Python type
        (`float`, `Currency`, `list[Account]`) or a polars dtype
        (`pl.List(pl.Struct(...))`). A returned column of another type is read
        as an input column is: an int column is a valid `float`, text is not.
    suppress_checks : Sequence[str]
        check aliases or codes to silence for this step.

    Examples
    --------
    ```python
    @frame_step(reads={"client_id": int}, writes={"bureau_score": float})
    def join_bureau(df: pl.DataFrame, floor: float = param(300.0)) -> pl.DataFrame:
        return df.join(BUREAU, on="client_id", how="left").with_columns(
            pl.col("bureau_score").clip(lower_bound=floor))
    ```
    """

    def make(fn: Callable) -> FrameStep:
        if reads is None or not isinstance(writes, dict):
            raise WiringError(
                f"frame step {name or fn.__name__}: declare the columns it reads, and the type of each column it adds "
                'or changes: @frame_step(reads=["client_id"], writes={"bureau_score": float})')
        inputs = tuple(reads.items()) if isinstance(reads, dict) else tuple((n, Any) for n in reads)
        return FrameStep(fn, inputs, tuple(writes.items()), name=fn.__name__ if name is None else name, id=id,
                         suppress_checks=tuple(suppress_checks))

    return make if fn is None else make(fn)
