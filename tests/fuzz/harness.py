"""Run one case on every engine, as a frame and as records, against the reference; cut down what fails; print it."""
import inspect
import re
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import polars as pl

from decikit.pipeline import branch, each, flow, loop, step
from decikit.types import Currency
from tests.fuzz import pool
from tests.fuzz.generate import Case, refused
from tests.fuzz.nodes import Branch, Each, Flow, Loop
from tests.fuzz.reference import Wiring, expected

ENGINES = ("interpreted", "stepped", "fused", "polars")
NAMES = {**vars(pool), "flow": flow, "step": step, "branch": branch, "loop": loop, "each": each}
# What the polars engine says of a pipeline that it does not run and the others do. A wrong value always counts.
POLARS_REFUSES = re.compile(
    "needs every column's dtype|also a column of the input frame|as one segment, which does not wire")


def failures(case: Case, engines: tuple[str, ...] = ENGINES, tally: Counter | None = None) -> dict[str, str]:
    """`{"fused record": what is wrong}` for each way of running the case that disagrees with the reference."""
    tally = Counter() if tally is None else tally
    if refused(case.tree):
        runs = [engine for engine in engines if not isinstance(attempt(lambda: build(case.tree, engine)), str)]
        return {f"{engine} build": "accepts a pipeline it must refuse" for engine in runs}
    want, found = expected(case.tree, case.data), {}
    for engine in engines:
        pipeline = attempt(lambda: build(case.tree, engine))
        if isinstance(pipeline, str):
            found[f"{engine} build"] = pipeline
            continue
        for way, got in answers(pipeline, case, want):
            wrong = got if isinstance(got, str) else differences(want, got, tally)
            if wrong:
                found[f"{engine} {way}"] = wrong
    not_run = [w for w, wrong in found.items() if w.startswith("polars") and POLARS_REFUSES.search(wrong)]
    tally["refused"] += bool(not_run)
    return {w: wrong for w, wrong in found.items() if w not in not_run}


def build(tree: Flow, engine: str) -> Any:
    return eval(str(tree), NAMES).compile(engine)


def answers(pipeline: Any, case: Case, want: list[dict | None]) -> Iterator[tuple[str, dict[int, dict] | str]]:
    """Each way of running the case, and the output it gives by row, or what is wrong with it.

    A frame holds the rows decikit must accept. Three of them, and one it must refuse, are run as records too.
    """
    good = [i for i, w in enumerate(want) if w is not None]
    yield "frame", attempt(lambda: dict(zip(good, dicts(pipeline.run(frame(case, good)), len(good)), strict=True)))
    yield "record", attempt(lambda: {i: pipeline.run(record(case, i)) for i in good[:3]})
    for i in [i for i, w in enumerate(want) if w is None][:1]:
        if not isinstance(attempt(lambda: pipeline.run(record(case, i))), str):
            yield "record", "wrong: accepts a row it must refuse"


def dicts(out: pl.DataFrame, rows: int) -> list[dict]:
    return out.to_dicts() if out.width else [{}] * rows      # a frame with no columns has lost its number of rows


def attempt(run: Any) -> Any:
    try:
        return run()
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def differences(want: list[dict | None], got: dict[int, dict], tally: Counter) -> str:
    wrong = [f"wrong {n} in row {i}: expected {want[i].get(n, 'no column')!r}, got {row.get(n, 'no column')!r}"
             for i, row in got.items() for n in sorted(want[i].keys() | row.keys())
             if n not in row or n not in want[i] or not same(want[i][n], row[n])]
    tally["wrong"] += len(wrong)
    return wrong[0] if wrong else ""


def same(a: Any, b: Any) -> bool:
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, Currency):
        return isinstance(b, (Currency, Decimal)) and Decimal(str(a)) == Decimal(str(b))
    return type(a) is type(b) and (a == b or a != a and b != b)


def in_decimals(row: dict) -> dict:
    """The row with its amounts as Decimals."""
    return {n: Decimal(str(v)) if isinstance(v, Currency) else v for n, v in row.items()}


def record(case: Case, row: int) -> dict:
    return in_decimals(case.data[row]) if case.inferred else case.data[row]


def frame(case: Case, rows: list[int]) -> pl.DataFrame:
    data = [in_decimals(case.data[i]) for i in rows]
    if case.inferred and data:
        return pl.DataFrame(data, infer_schema_length=None)
    return pl.DataFrame(data, schema=schema(case))


def schema(case: Case) -> dict[str, Any]:
    columns = case.data[0] if case.data else Wiring(case.tree).inputs
    return {n: pool.DTYPES[pool.ROW[n]] for n in sorted(columns)}


# ---- the smallest case that still fails ------------------------------------------------------------------------------

def shrink(case: Case, engine: str, wrong: str, tries: int = 150) -> Case:
    """The smallest case found, removing one thing at a time, that still fails in the way of `wrong`."""
    for smaller in cuts(case):
        if tries <= 0:
            break
        tries -= 1
        if kind(wrong) in map(kind, failures(smaller, (engine,)).values()):
            return shrink(smaller, engine, wrong, tries)
    return case


def cuts(case: Case) -> Iterator[Case]:
    if len(case.data) > 1:
        yield from (case._replace(data=[row]) for row in case.data)
    if case.inferred:
        yield case._replace(inferred=False)
    before = Wiring(case.tree).inputs
    for tree in trees(case.tree):
        if refused(tree):
            continue
        gone = before - Wiring(tree).inputs
        yield case._replace(tree=tree, data=[{n: v for n, v in row.items() if n not in gone} for row in case.data])


def trees(node: Any) -> list:
    """`node` with one part removed, in every way there is."""
    match node:
        case Flow(nodes=nodes):
            swaps = [(i, ()) for i in range(len(nodes)) if len(nodes) > 1]
            swaps += [(i, n.nodes) for i, n in enumerate(nodes) if isinstance(n, Flow)]
            swaps += [(i, (arm,)) for i, n in enumerate(nodes) if isinstance(n, Branch) for arm in n.arms]
            swaps += [(i, (n.body,)) for i, n in enumerate(nodes) if isinstance(n, Loop)]
            bare = [{f: type(getattr(node, f))()} for f in ("emits", "drops", "reads", "writes") if getattr(node, f)]
            swaps_inside = [(i, (t,)) for i, n in enumerate(nodes) for t in trees(n)]
            return ([node._replace(nodes=(*nodes[:i], *new, *nodes[i + 1:])) for i, new in swaps]
                    + [node._replace(**b) for b in bare]
                    + [node._replace(nodes=(*nodes[:i], *new, *nodes[i + 1:])) for i, new in swaps_inside])
        case Branch(arms=arms):
            return [node._replace(modifies=names) for names in fewer(node.modifies)] + [
                node._replace(arms=(*arms[:i], t, *arms[i + 1:])) for i, arm in enumerate(arms) for t in trees(arm)]
        case Loop():
            return [node._replace(carries=names) for names in fewer(node.carries)] + [
                node._replace(most=n) for n in range(1, node.most)] + [node._replace(body=t) for t in trees(node.body)]
        case Each():
            return [node._replace(body=t) for t in trees(node.body)]
    return []


def fewer(names: tuple) -> list[tuple]:
    return [names[:i] + names[i + 1:] for i in range(len(names)) if len(names) > 1]


def kind(wrong: str) -> str:
    """What is wrong without its names and numbers, to tell one kind of failure from another."""
    if wrong.startswith("wrong"):
        return "wrong " + ("column" if "no column" in wrong else "refusal" if "accepts" in wrong else "value")
    return re.sub(r"[\w./@]*\d[\w./@]*|'[^']*'|\[[^\]]*\]", "_", wrong)[:70]


# ---- what a failure prints -------------------------------------------------------------------------------------------

IMPORTS = """import datetime
from datetime import date, timedelta
from decimal import Decimal as D

import polars as pl
from polars import Boolean, Date, Decimal, Float64, Int64, List, String, Struct

from decikit.pipeline import allow_fallback, branch, each, flow, frame_step, loop, missing_as, param, step
from decikit.types import Currency, Text
nan, inf = float("nan"), float("inf")
"""


def script(case: Case, engine: str, way: str) -> str:
    """A script that runs the case, needing nothing but decikit."""
    source = str(case.tree)
    steps = {f: f.__name__ for f in (*pool.STEPS, *pool.CONDITIONS, *pool.TIERS)}
    steps |= {f.fn: f.name for f in pool.FRAME_STEPS}
    used = [inspect.getsource(fn) for fn, name in steps.items() if re.search(rf"\b{name}\b", source)]
    if way == "record":
        data = str(record(case, 0))
    else:
        rows = [in_decimals(row) for row in case.data]
        how = "infer_schema_length=None" if case.inferred and rows else f"schema={schema(case)}"
        data = f"pl.DataFrame({rows}, {how})"
    data = data.replace("Decimal('", "D('")
    return "\n".join([IMPORTS, *used, f"pipe = {source}", f"data = {data}",
                      f"result = pipe.run(data, engine={engine!r})", "print(result)"])


def report(seed: int, case: Case, way: str, wrong: str) -> str:
    """One failure, cut down and ready to paste."""
    engine = way.split()[0]
    small = shrink(case, engine, wrong)
    way, wrong = next((w, m) for w, m in failures(small, (engine,)).items() if kind(m) == kind(wrong))
    return f"seed {seed}, {way}: {wrong}\nPaste into a file and run:\n\n{script(small, *way.split())}"
