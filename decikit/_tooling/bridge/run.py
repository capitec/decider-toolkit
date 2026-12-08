"""Run a pipeline to the end in plain Python, so the editor's Python debugger stops at breakpoints in its steps.

    python -m decikit._tooling.bridge.run app/flow.yaml --data rows.json
"""
from __future__ import annotations

import argparse
import json
import sys

from decikit.pipeline._engine.run import InterpretedEngine
from decikit.pipeline._engine.run.runners import interpreted

from .bridge import Bridge
from .building import base_params

_CALLERS = (interpreted.InterpretedRunner._call.__code__, interpreted._frame.__code__)


def runner_frame():
    """The nearest interpreted-runner frame above the caller, or `None` outside a run."""
    f = sys._getframe(1)
    while f is not None:
        if f.f_code in _CALLERS:
            return f
        f = f.f_back
    return None


def node_path() -> str | None:
    """The path of the flow node running on this thread, or `None` outside a run.

    An editor evaluates this at a breakpoint to tell which node a shared function was called for.

    Examples
    --------
    ```python
    node_path()   # 'credit/affordable/eligible'
    ```
    """
    f = runner_frame()
    return f.f_locals["node"].origin.path if f else None


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m decikit._tooling.bridge.run")
    p.add_argument("file", help="a pipeline .py, or a flow .yaml/.json")
    p.add_argument("--pipeline", help="the pipeline's name in a .py (default: the last one found)")
    p.add_argument("--data", help="rows: a JSON/CSV/Parquet file (default: SAMPLE or sample_request.json)")
    p.add_argument("--row", type=int, help="run only this record: its 0-based position in the rows")
    p.add_argument("--params", help="JSON params merged over the flow's own, keyed like its PARAMS")
    a = p.parse_args(argv)
    b = Bridge()
    b.describe(a.file, a.pipeline)
    rows = b._rows(a.data)
    print(f"rows: {a.data or ('SAMPLE in the module' if getattr(b.mod, 'SAMPLE', None) else 'sample_request.json')}", file=sys.stderr)
    if a.row is not None:
        if not 0 <= a.row < rows.height:
            p.error(f"--row {a.row} is out of range: the data has {rows.height} rows")
        rows = rows.slice(a.row, 1)
    out = InterpretedEngine().bind(b.step).run(rows, params=base_params(b.mod, json.loads(a.params) if a.params else None, b._build_params))
    print(out)


if __name__ == "__main__":
    main()
