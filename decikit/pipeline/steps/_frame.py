from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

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
    # (name, type) pairs; `None` when unknown.
    inputs: tuple[tuple[str, Any], ...] | None = None
    outputs: tuple[tuple[str, Any], ...] | None = None

    def __call__(self, df: Any, **params: Any) -> Any:
        return call_with_defaults(self.fn, df, **params)

    def to_ir(self, ctx: IRContext) -> CallNode:
        inputs = None if self.inputs is None else tuple(Input(n, t) for n, t in self.inputs)
        outputs = None if self.outputs is None else tuple(Output(n, t) for n, t in self.outputs)
        return CallNode(ctx.origin(self), "frame", self.fn, inputs, outputs, harvest(self.fn)[1])


def frame_step(
    fn: Callable | None = None,
    /,
    *,
    name: str | None = None,
    reads: list[str] | dict[str, Any] | None = None,
    writes: list[str] | dict[str, Any] | None = None,
    id: str | None = None,
    suppress_checks: Sequence[str] = (),
) -> Any:
    """Make a `DataFrame -> DataFrame` function a step, directly or as a decorator.

    Arguments after the frame are `param()`s, set from the params document
    like a plain step's. With both `reads` and `writes` declared, the step can
    be `.relabel()`ed.

    Parameters
    ----------
    reads : list[str] | dict[str, Any] | None
        the columns it reads. `None` means unknown: names read after it
        are checked against its actual output when it runs. A dict gives
        their types, as a plain step's annotations do: a served JSON
        request's ISO strings become `date`s where a type says so
        (`{"accounts": list[Account]}`, `Account` a TypedDict with a
        `date` field), and a column that is null on every row, as a
        record's missing value is, has that type. With no type declared it
        is polars' `Null`, on which `.str` and `.dt` functions and joins
        raise.
    writes : list[str] | dict[str, Any] | None
        the columns it adds or replaces; `None` means unknown. A dict
        declares each column's polars dtype, which keeps a nested column's
        shape when its values can't show it (an all-empty list infers
        `List(Null)`), e.g. `writes={"clean": pl.List(pl.Struct(...))}`.

    suppress_checks : Sequence[str]
        check aliases or codes to silence for this step.

    Examples
    --------
    ```python
    @frame_step(reads=["client_id"], writes=["bureau_score"])
    def join_bureau(df: pl.DataFrame, floor: float = param(300.0)) -> pl.DataFrame:
        return df.join(BUREAU, on="client_id", how="left").with_columns(
            pl.col("bureau_score").clip(lower_bound=floor))
    ```
    """

    def make(fn: Callable) -> FrameStep:
        return FrameStep(fn, _typed(reads), _typed(writes), name=fn.__name__ if name is None else name, id=id,
                         suppress_checks=tuple(suppress_checks))

    return make if fn is None else make(fn)


def _typed(names: list[str] | dict[str, Any] | None) -> tuple[tuple[str, Any], ...] | None:
    if names is None:
        return None
    return tuple(names.items()) if isinstance(names, dict) else tuple((n, Any) for n in names)
