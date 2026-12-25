"""One record in and out of a run: its values into one-row arrays, and a stored value back to what a caller reads."""
from __future__ import annotations

import decimal
from typing import Any, Callable, Mapping, NamedTuple

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary.convert import Rule, array_of, stored
from decikit.pipeline._engine.compile.declared import may_hold
from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.run.loose import amounts, rows_frame
from decikit.pipeline._engine.run.state import State, declared_dtype, input_rules, record_value, series
from decikit.pipeline._engine.run.zones import holds_zone
from decikit.pipeline._engine.types import decimal_boxer, decimal_info
from decikit.pipeline._engine.wiring.plan import NodeVersion, Plan
from decikit.types.decimal import Decimal
from decikit.types.nested import struct_item


class InputGroup(NamedTuple):
    """The input columns stored in one dtype, each with its rule and the types that pass without a look at the value."""

    dtype: np.dtype
    versions: list[NodeVersion]
    rules: list[tuple[frozenset, Rule]] | None   # `None` when the dtype alone says what every input takes


def input_groups(plan: Plan) -> list[InputGroup]:
    # Decided once per plan, so that a record asks nothing of an annotation.
    rules, groups = input_rules(plan), {}
    for v in plan.versions:
        if v.producer is None:
            groups.setdefault(rules[v.id].dtype, []).append(v)
    out = []
    for dtype, versions in groups.items():
        own = [(r.exact or frozenset(), r) for r in (rules[v.id] for v in versions)]
        out.append(InputGroup(dtype, versions, None if all(r.plain for _, r in own) else own))
    return out


def load_record(state: State, record: Mapping[str, Any], group: InputGroup) -> None:
    """Write `record`'s value of every input of `group` into a new one-row `state`.

    One array per dtype, viewed per input, is far cheaper than one array per input.
    """
    dtype, versions, rules = group
    given = [v for v in versions if v.name in record]
    if not given:
        return
    xs = [record[v.name] for v in given]
    subject = lambda k: f"input '{given[k].name}'"
    if rules is not None:
        own = rules if len(given) == len(versions) else [r for v, r in zip(versions, rules) if v.name in record]
        if not all([type(x) in exact for x, (exact, _) in zip(xs, own)]):   # a list: a generator costs more
            xs = [stored(x, r, subject, k) for k, (x, (_, r)) in enumerate(zip(xs, own))]
    block, valid = array_of(xs, dtype, subject)
    if dtype.kind != "O":
        # Read-only like a column read from a frame, so one kernel specialisation serves both.
        block.flags.writeable = False
    for k, v in enumerate(given):
        state.values[v.id] = block[k:k + 1]
        if valid is not None and not valid[k]:
            state.valid[v.id] = np.zeros(1, bool)


def amount_inputs(plan: Plan) -> dict[str, tuple[NodeVersion, pl.Decimal | None]]:
    """The input columns that may hold an amount, by name: one of a Decimal type with its column type, another with `None`."""
    return {v.name: (v, declared_dtype(v.annotation) if decimal_info(v.annotation) else None) for v in plan.versions
            if v.producer is None and may_hold(v.annotation, kind=Decimal)}


def record_frame(state: State, record: Mapping[str, Any], money: Mapping[str, tuple[NodeVersion, pl.Decimal | None]]) -> pl.DataFrame:
    """The one-row frame a frame step sees of the `record` `state` was loaded with.

    It holds the values as they were sent, as a frame of that row would. Only an input of `money` is the amount it
    was read as, because a record may spell one as text or a float.
    """
    if not record:
        return pl.DataFrame([{}])   # a row as well
    row, own = dict(record), {}
    for name in row.keys() & money.keys():
        v, dtype = money[name]
        if dtype is None:
            row[name] = amounts(row[name])
        else:
            own[name] = dtype
            row[name] = None if v.id in state.valid else decimal.Decimal(int(state.values[v.id][0])).scaleb(-dtype.scale)
    return rows_frame([row], schema_overrides=own)


def in_a_frame(name: str, x: Any, annotation: Any = None) -> Any:
    """`x` as a frame hands it back when it holds a time with a zone, which polars turns into UTC; else `x` itself."""
    if not holds_zone(x):
        return x
    return series(name, np.fromiter([x], object, 1), None, annotation).to_list()[0]


def read_back(annotation: Any) -> Callable[[Any], Any] | None:
    """How a stored value of `annotation` is handed back to a caller, or `None` when it is handed back as stored."""
    if (box := decimal_boxer(annotation)) is not None:
        return box
    return (lambda x: record_value(x, annotation)) if struct_item(base_annotation(annotation)) else None
