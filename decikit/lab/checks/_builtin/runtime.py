from __future__ import annotations

import warnings
from typing import Any, Iterator, Literal

from decikit.pipeline import InterpretedEngine
from decikit.lab.checks._base import Check, CheckContext
from decikit.lab.checks._builtin._agreement import first_difference
from decikit.lab.checks._report import Finding, Severity, SkippedCheck
from decikit.lab.testing import corpus

__all__ = ["CrashProbe", "ModeDivergence"]


def _cases(ctx: CheckContext, check: Check) -> dict:
    try:
        return corpus(ctx.pipeline)
    except TypeError as e:
        ctx.skipped.append(SkippedCheck(check=check.type, code=check.code, reason=str(e)))
        return {}


class CrashProbe(Check):
    """Runs the flow over the generated boundary cases (zero, negative, null, extremes) and reports crashes by case."""

    type: Literal["crash_probe"] = "crash_probe"
    code = "DCD501"
    executes = True
    severity: Severity = Severity.ERROR

    def run(self, ctx: CheckContext) -> Iterator[Finding]:
        exe = InterpretedEngine().bind(ctx.pipeline)
        for name, frame in _cases(ctx, self).items():
            try:
                exe.run(frame, ctx.params)
            except Exception as e:
                yield ctx.finding(ctx.ir, f"case {name!r}: {type(e).__name__}: {e}",
                                  fix="guard the input the case moves, or declare it required", case=name)


class ModeDivergence(Check):
    """A step whose compiled answer visibly differs from Python's.

    Runs each compiled step on 200 records made from its input types and its own constants, and reports
    the first record whose answers differ. A step that runs in Python anyway is left out, and so is a
    record Python itself refuses. A difference in the last digits of a float is not reported. Params
    keep their defaults; a step that can't be tested is listed in `report.skipped`.

    Examples
    --------
    ```python
    checks.run(pipeline, [checks.standard, "mode_divergence"])
    ```
    """

    type: Literal["mode_divergence"] = "mode_divergence"
    code = "DCD505"
    executes = True
    severity: Severity = Severity.ERROR

    def run(self, ctx: CheckContext) -> Iterator[Finding]:
        done: dict[Any, Any] = {}
        for node in ctx.calls():
            if node.kind != "scalar":
                continue
            # A step used in several places is compared once.
            key = node.fn, repr((node.inputs, node.outputs, node.params, node.consts))
            if key not in done:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")   # numpy's, over values no real record holds
                    done[key] = first_difference(node)
            got, path = done[key], node.origin.path
            if isinstance(got, str):
                ctx.skipped.append(SkippedCheck(check=self.type, code=self.code, reason=f"{path}: {got}"))
            elif got is not None:
                record, python, compiled = got
                src = ctx.source(node)
                yield ctx.finding(node, f"{path}: the compiled step gives {compiled} where Python gives {python}, for {record}",
                                  "rewrite the expression that differs; the known ones are listed under "
                                  "'What a kernel answers differently' in the compiled modes guide",
                                  line=src.start if src else None, record=str(record), python=str(python),
                                  compiled=str(compiled))
