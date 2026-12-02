"""A stateless, read-only view of every pipeline column at a paused debugpy frame.

An editor evaluates `observe()` in the paused frame to read each column's value,
whether it has been set for the record, who last wrote and changed it, and a
bounded write history, without starting a `Bridge`.
"""
from __future__ import annotations

import json
import math

from decikit._tooling.bridge.lineage import attribution, latest, names as column_names, written as written_versions


def _jsonable(value):
    item = getattr(value, "item", None)
    if callable(item):
        try:
            value = item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        # JSON has no inf/nan; json.dumps would emit Infinity/NaN, which JSON.parse rejects.
        return "inf" if value > 0 else "-inf" if value < 0 else "nan"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _valid(state, version, row):
    mask = state.valid.get(version.id)
    return mask is None or bool(mask[row])


def snapshot(state, row=0, depth=20) -> dict:
    """Every column's state for one record, as plain data.

    A column is `set` when at least one version is valid on `row`; otherwise its
    step has not run for this record yet. `history` keeps the last `depth` valid
    versions in production order. A loop reuses one version id per iteration, so
    history records a carried name once, not once per iteration.
    """
    plan = state.plan
    steps = {c.node.origin.path for c in plan.calls}
    columns = []
    for name in column_names(state, plan):
        versions = written_versions(state, plan, name)
        valid = [v for v in versions if _valid(state, v, row)]
        entry = {"name": name, "set": bool(valid), "value": None, "writtenBy": None,
                 "changedBy": None, "versions": len(valid), "dtype": None, "history": []}
        if valid:
            now = latest(state, versions, row)
            written, changed = attribution(state, name, versions, row, steps)
            series = state.column(name, now)
            history = [{"step": v.producer or "input", "value": _jsonable(state.column(name, v)[row])}
                       for v in valid]
            entry.update(
                value=_jsonable(series[row]),
                writtenBy=written or "input",
                changedBy=changed or "input",
                dtype=str(series.dtype),
                history=history[-depth:] if depth else [],
            )
        columns.append(entry)
    return {"row": row, "columns": columns}


def observe(row=0, depth=20) -> str:
    """Find the nearest runner frame and return its record's columns as JSON.

    Evaluated at a breakpoint; returns an empty result outside a run.
    """
    from decikit._tooling.bridge.run import runner_frame

    f = runner_frame()
    if f is None:
        return json.dumps({"row": row, "columns": [], "node": None})
    result = snapshot(f.f_locals["state"], row=row, depth=depth)
    result["node"] = f.f_locals["node"].origin.path
    return json.dumps(result, default=str)
