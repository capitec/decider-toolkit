# Where a run needs to know about time zones: which plans are row steps only, and what zones values hold.
from __future__ import annotations

import datetime as dt
import typing
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import typing_extensions as te

from decikit.exceptions import EngineError

from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.types import annotation_cache
from decikit.pipeline._engine.wiring.plan import Plan


# Keyed by the plan's identity.
@lru_cache(maxsize=64)
def row_steps_only(plan: Plan) -> bool:
    # No frame step, so a record runs without a polars frame.
    return not any(c.node.kind == "frame" for c in plan.calls)


@annotation_cache
def may_hold(annotation: Any, *, kind: type) -> bool:
    """Whether a value declared `annotation` may be a `kind` or have one inside it, as a bare `dict` or `Any` may."""
    seen, todo = set(), [annotation]
    while todo:
        x = todo.pop()
        a = base_annotation(x)
        if x is None or a in (Any, object, dict, list, tuple) or isinstance(a, type) and issubclass(a, kind):
            return True
        if te.is_typeddict(a):
            if a not in seen:   # one that holds itself is looked at once
                seen.add(a)
                todo += te.get_type_hints(a).values()
        elif typing.get_origin(a) is not typing.Literal:
            todo += typing.get_args(a)
    return False


def zone_paths(value: Any, path: tuple = (), into: dict | None = None) -> dict[tuple, set]:
    # The zones of every `datetime` in `value` by where it sits: `None` for naive, a name or an offset for aware.
    into = {} if into is None else into
    if isinstance(value, dt.datetime):
        tz = value.tzinfo
        into.setdefault(path, set()).add(None if tz is None else tz.key if isinstance(tz, ZoneInfo)
                                         else "UTC" if tz is dt.timezone.utc else value.utcoffset())
    elif isinstance(value, dict):
        for k, v in value.items():
            zone_paths(v, path + (k,), into)
    elif isinstance(value, (list, tuple)):
        inner = path + (None,)
        for v in value:
            zone_paths(v, inner, into)
    return into


_PLAIN = frozenset((float, int, str, bool, type(None)))


def _kinds(value: Any, seen: set) -> set:
    if isinstance(value, dt.datetime):
        seen.add(value.tzinfo is None)
    elif isinstance(value, (dict, list, tuple)):
        for v in value.values() if isinstance(value, dict) else value:
            if type(v) not in _PLAIN:   # a record's list of items is mostly these, and a call each costs more
                _kinds(v, seen)
    return seen


def holds_zone(value: Any) -> bool:
    """Whether `value` is a `datetime` with a time zone or has one anywhere inside it."""
    return type(value) not in _PLAIN and False in _kinds(value, set())


def mixes_zones(value: Any) -> bool:
    # A naive and an aware `datetime` at one place: no one column holds both. The cheap walk finds whether the
    # value holds both kinds anywhere; only then are the places compared.
    return len(_kinds(value, set())) == 2 and any(None in z and len(z) > 1 for z in zone_paths(value).values())


def has_datetime_dtype(dtype: pl.DataType) -> bool:
    # A `Datetime` anywhere in a polars dtype: where a zone can be dropped or relabelled.
    if isinstance(dtype, pl.Datetime):
        return True
    if isinstance(dtype, (pl.List, pl.Array)):
        return has_datetime_dtype(dtype.inner)
    return isinstance(dtype, pl.Struct) and any(has_datetime_dtype(f.dtype) for f in dtype.fields)


def zoned_series(name: str, values: list, keep_zones: bool) -> pl.Series | None:
    # Not left to polars, which takes a zone from the first row and drops an offset below the top level: a naive
    # beside an aware time is refused, and aware ones polars cannot hold as they are (a fixed offset, or two zones)
    # stay Python datetimes, which the reply writes as ISO text.
    zones = zone_paths(values)
    if any(None in z and len(z) > 1 for z in zones.values()):
        raise EngineError(f"output {name!r} mixes timestamps with and without a time zone; return all of one kind")
    aware = [z - {None} for z in zones.values() if z - {None}]
    if keep_zones and aware and not all(len(z) == 1 and isinstance(next(iter(z)), str) for z in aware):
        return pl.Series(name, values, dtype=pl.Object)
    return None
