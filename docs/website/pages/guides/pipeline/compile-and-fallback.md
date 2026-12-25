---
icon: lucide/zap
---

# Compiled modes and fallback

`pipeline.compile(mode)` turns a pipeline into an `Executable` that runs in one of three modes. All three give the same answers. They differ in speed, in where a debug session can pause, and in what happens to a step numba cannot compile.

## Example

```python
import warnings
from datetime import date

from decikit.exceptions import EngineError
from decikit.pipeline import FusedEngine, flow, param


def disposable(income: float, expenses: float) -> float:
    return income - expenses


def month_end(applied_on: date) -> bool:
    return applied_on.day >= 25


def affordable(disposable: float, month_end: bool, floor: float = param(500.0)) -> bool:
    return disposable >= (floor * 2 if month_end else floor)


pipeline = flow(disposable, month_end, affordable, name="afford")
record = {"income": 1000.0, "expenses": 300.0, "applied_on": date(2026, 1, 15)}

for mode in ("interpreted", "stepped", "fused"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print(mode, pipeline.compile(mode).run(record)["affordable"])

exe = pipeline.compile("fused")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    exe.run(record)
print(caught[0].category.__name__, caught[0].message)
print(exe.fallbacks())

try:
    FusedEngine(strict_compile=True).bind(pipeline).run(record)
except EngineError as e:
    print(type(e).__name__, e)
```

```text
interpreted True
stepped True
fused True
FallbackWarning afford/month_end runs in Python, row by row: reads 'applied_on' as <class 'datetime.date'>, which no kernel takes
{'afford/month_end': "reads 'applied_on' as <class 'datetime.date'>, which no kernel takes"}
StrictCompileError afford/month_end runs in Python, row by row: reads 'applied_on' as <class 'datetime.date'>, which no kernel takes; accept it with @allow_fallback, or run engine='interpreted'
```

## How it works

1. `compile("interpreted")` runs each step as a Python function, row by row. Use it to debug and as the reference answer.
2. `compile("stepped")` runs each step as its own numba kernel over all rows. A debug session can pause at every step.
3. `compile("fused")` joins consecutive compilable steps into one kernel, and packs branches and loops of plain scalar steps in too. It is the default, and what `decikit serve` uses.
4. `month_end` reads a `date`, which no kernel takes, so it runs in Python while `disposable` and `affordable` stay compiled. The fused mode warns once per executable with a `FallbackWarning`, and `fallbacks()` lists every such step with its reason.
5. `FusedEngine(strict_compile=True)` raises a `StrictCompileError` at the first run instead of warning. Use it in CI to keep a fallback from slipping in.

`pipeline.run(df)` follows the default engine. Pick one for a block with `with decikit.pipeline.engine("interpreted"):` or for one call with `run(df, engine="interpreted")`. A fused `run` binds on every call, so on a small frame, compile once and call the executable.

## What falls back

A kernel holds numbers, `Decimal`, `Currency`, `Text`, `Struct` and `Columnar`. A step that reads or writes a `str`, `date`, `dict` or `list[...]` runs in Python, as does one whose body numba refuses (an `import` inside it, an unsupported method).

So does a step that reads a global or a closure variable compiled code cannot follow when it changes: an object of your own class, a `@vectorize` function, a masked array, a subclass of `float`. Read a number, text, tuple or numpy array instead, or take the value as a `param()`.

Frame steps always run over polars and are not fallbacks. Errors at run time, such as a `ZeroDivisionError`, are never a fallback; they propagate with a note naming the step. [Types and money](types-and-money.md) covers what compiles.

To accept a fallback, put `@allow_fallback` on the step function. Its warning stops, strict mode allows it, and `fallbacks()` still lists it. To silence every fallback warning, filter the category:

```python
from decikit import FallbackWarning

warnings.filterwarnings("ignore", category=FallbackWarning)
```

Python-row speed is below 1M rows/s, against hundreds of millions for a kernel, so fix a fallback that sits on a hot path.

## The first call

Binding is cheap. The first `run` of a compiled executable compiles the steps and builds the kernels, which takes a large fraction of a second. Later calls reuse them, and so does a second executable built from the same steps:

```python
import time

def surplus(income: float, expenses: float, buffer: float = param(250.0)) -> float:
    return income - expenses - buffer

def timed(exe):
    t = time.perf_counter()
    exe.run(record)
    return time.perf_counter() - t

fresh = flow(surplus, name="s").compile("fused")
first, warm = timed(fresh), timed(fresh)
print(first > 20 * warm)
```

```text
True
```

Compiled steps are cached on disk in `__pycache__` next to their file, so an edited step recompiles once. The assembled kernels live in memory, so each new process pays for them again. That is why `decikit build` and server staging score a sample record before traffic arrives. In your own service, call `run` once with a representative record at start-up. Changing a param value never recompiles.

To measure your own pipeline, time warm calls, reuse one params object, and check `fallbacks()` first. Timing the first call measures numba, not your pipeline. The repository's `benchmarks/` scripts (for example `uv run python benchmarks/modes.py`) measure throughput and latency per mode.

## Lazy frames and the polars engine

`pipeline.run(pl.scan_parquet(...))` returns a `LazyFrame` plan on the polars engine. Every step still runs on the fused engine's kernels, on each batch polars hands it, so a file larger than memory can be scanned, scored and sunk back to parquet:

```python
import polars as pl

plan = pipeline.run(pl.scan_parquet("applications.parquet"))   # nothing has run yet
plan.sink_parquet("decisions.parquet")                         # streamed batch by batch
```

Bind once with `pipeline.compile("polars")`. A frame step needs the whole frame, so the engine splits the pipeline at frame steps: the row-local steps between them stream, and each frame step runs once on every row. `exe.segments` shows the split. The output equals the fused engine's, and `assert_equivalent` checks the polars engine with the others.

The engine refuses what it cannot answer exactly like the fused engine: a `trace=` sink, `session()`, qualified emits, and outputs whose polars type is unknown until values arrive (a plain `dict`, a bare `list`). Annotate the output and it works. See the [polars engine architecture](../../architecture/engine/polars.md).

## Common mistakes

!!! warning "Silent fallbacks in a service"
    A fallback only warns. Turn on `strict_compile=True` in CI so a new `date` or `dict` input cannot slow a hot path unnoticed.

## Next

- [Types, text, money and nested data](types-and-money.md) lists the types that compile.
- [Projects and serving](projects-and-serving.md) shows `decikit build` and warm-up.
- [Runners](../../architecture/engine/runners.md), [compile](../../architecture/engine/compile.md) and the [numba cache](../../architecture/engine/cache.md).
