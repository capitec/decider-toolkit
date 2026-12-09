# Where a run needs to know about time zones: which plans are row steps only, and what zones values hold.
from __future__ import annotations

import datetime as dt
import typing
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import typing_extensions as te

from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.wiring.plan import Plan


# Keyed by the plan's identity.
@lru_cache(maxsize=64)
def row_steps_only(plan: Plan) -> bool:
    # No frame step, so a record runs without a polars frame.
    return not any(c.node.kind == "frame" for c in plan.calls)


@lru_cache(maxsize=256)
def _holds(annotation: Any) -> bool:
    a = base_annotation(annotation)
    if a is dt.datetime or annotation is None or a in (Any, object):
        return True
    if te.is_typeddict(a):
        return any(_holds(h) for h in te.get_type_hints(a).values())
    args = typing.get_args(a)
    if typing.get_origin(a) is typing.Literal:
        return False
    return any(_holds(x) for x in args) if args else a in (dict, list, tuple)


def holds_datetime(annotation: Any) -> bool:
    # A bare `dict` or `Any` may hold one.
    try:
        return _holds(annotation)
    except TypeError:
        return True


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


def _kinds(value: Any, seen: set) -> set:
    if isinstance(value, dt.datetime):
        seen.add(value.tzinfo is None)
    elif isinstance(value, dict):
        for v in value.values():
            _kinds(v, seen)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _kinds(v, seen)
    return seen


def mixes_zones(value: Any) -> bool:
    # A naive and an aware `datetime` at one place: no one column holds both. The cheap walk finds whether the
    # value holds both kinds anywhere; only then are the places compared.
    return len(_kinds(value, set())) == 2 and any(None in z and len(z) > 1 for z in zone_paths(value).values())
