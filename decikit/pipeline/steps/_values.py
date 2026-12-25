from __future__ import annotations

import keyword
import typing as t

from pydantic import AfterValidator, BaseModel, ConfigDict, WrapValidator

from decikit.types._serde import FrameDoc
from decikit.types.exact import refuse_converted

T = t.TypeVar("T")


def _identifier(name: str) -> str:
    if not name:
        raise ValueError("no parameter chosen: pick a parameter or type its name")
    # The name becomes a field of the step's params namedtuple.
    if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
        fixed = name.replace("-", "_").replace(" ", "_").lstrip("_") + ("_" if keyword.iskeyword(name) else "")
        raise ValueError(f"param name {name!r} must be a Python identifier not starting with '_'; "
                         f"rename it, e.g. {fixed!r}")
    return name


_Name = t.Annotated[str, AfterValidator(_identifier)]


class ParamRef(BaseModel):
    """A config value read from the params document instead of written inline.

    `{"param": "hi_thresh", "default": 0.7}` is a local param of the step;
    `{"param": "base_rate", "shared": true}` reads `shared.base_rate`.

    Examples
    --------
    ```python
    ThresholdRule(name="hi", column="score", threshold=ParamRef(param="hi_thresh", default=0.7))
    # params document: {"hi": {"hi_thresh": 0.8}}
    ```
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    param: _Name
    default: t.Any = None
    shared: bool = False


class TableRef(BaseModel):
    """A table-valued config field whose rows come from the params document.

    `{"table": "prices"}` makes a required param `prices` of the owning step,
    which declares the columns and dtypes, so editing rows or their count
    never recompiles. In the params document the rows sit under the step's
    node path, as a list with one dict per row and a value for every column.
    `{"table": "prices", "shared": true}` reads `shared.prices` instead, so
    several steps can use one table. `parameters()` reports the param as
    `{"type": "table", "schema": {column: dtype}, "required": True}`;
    `defaults()` shows it as `[]` (no rows) to say where the rows go.

    Examples
    --------
    ```python
    DecisionTableConfig(name="pricing", rows=TableRef(table="prices"), ...)
    # inside flow(..., name="loans"), the params document is
    # {"loans": {"pricing": {"prices": [{"product": "loan", "rate": 0.1}, {"product": "card", "rate": 0.2}]}}}
    ```
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: _Name
    shared: bool = False


def _exact_value(given: t.Any, handler: t.Callable[[t.Any], t.Any]) -> t.Any:
    value = handler(given)
    if not isinstance(value, ParamRef):
        refuse_converted(given, value)
    elif value.default is not None:
        refuse_converted(value.default, handler(value.default), f"the default of param {value.param!r}: ")
    return value


Value = t.Annotated[t.Union[T, ParamRef], WrapValidator(_exact_value)]
"""`Value[float]` accepts a literal (`0.7`) or a `ParamRef` dict. Nothing is converted: `"0.7"` or `true` is refused,
as the literal and as the ref's default."""

TableValue = t.Union[FrameDoc, TableRef]
"""A table field: rows inline (a list of row dicts, or `{"data": [...]}`), or `{"table": "<param>"}` for rows
from the params document (see `TableRef`)."""
