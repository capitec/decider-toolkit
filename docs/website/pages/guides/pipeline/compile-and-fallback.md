---
icon: lucide/zap
---

# Compiled modes and fallback

`pipeline.compile(mode)` turns a pipeline into an `Executable` that runs in one of three modes. They give the same answers except where numba computes differently; the short list is in [What a kernel answers differently](#what-a-kernel-answers-differently). They also differ in speed, in where a debug session can pause, and in what happens to a step numba cannot compile.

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

A kernel holds numbers, `Decimal`, `Currency`, `Text`, `Struct` and `Columnar`. A step that reads or writes a `str`, `date`, `dict` or `list[...]` runs in Python, as does one whose body numba refuses (an `import` inside it, an unsupported method) or [gets wrong](#what-a-kernel-gets-wrong). Frame steps always run over polars and are not fallbacks. Errors at run time, such as a `ZeroDivisionError`, are never a fallback; they propagate with a note naming the step. [Types and money](types-and-money.md) covers what compiles.

To accept a fallback, put `@allow_fallback` on the step function. Its warning stops, strict mode allows it, and `fallbacks()` still lists it. To silence every fallback warning, filter the category:

```python
from decikit import FallbackWarning

warnings.filterwarnings("ignore", category=FallbackWarning)
```

Python-row speed is below 1M rows/s, against hundreds of millions for a kernel, so fix a fallback that sits on a hot path.

## What a kernel gets wrong

numba would compile a few constructs to a wrong answer. Such a step is not compiled: it runs in Python, where the answer is right, and the warning says what to write so that it compiles.

```python
def standard_term(term: float) -> bool:
    return term in {12, 24, 36}          # numba would cut 12.9 to 12 and find it

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print(flow(standard_term, name="p").compile("fused").run({"term": 12.9}))
print(caught[0].message)
```

```text
{'term': 12.9, 'standard_term': False}
p/standard_term runs in Python, row by row: NotCompiled: a number looked up in a set or dict of ints or bools is cut to that type first, so 12.9 is found in {12, 24}: write the members as floats, `x in {12.0, 24.0}`
```

| Construct | Write instead |
|---|---|
| a float looked up in a set or dict of ints: `x in {12, 24}` | `x in {12.0, 24.0}`, or a tuple: `x in (12, 24)` |
| a float stored in a list or dict of ints: `totals = [0] * n`, then `totals[k] += amount` | `totals = [0.0] * n` |
| the same with any number and a list, set or dict of bools | start it with `0` or `0.0` |
| `str(x)`, `repr(x)` or `f"{x}"` of anything but an `int`, a `bool` or (for `str`) a text | compare the value itself |
| the same in an error: `raise ValueError(f"too low: {x}")` | `raise ValueError("too low", x)` |
| a `Decimal` or `Currency` in a range: `amount in range(3)` | `0 <= amount < 3` |
| `~flag` on a bool | `not flag` |

The table looks at types, not values, so it also refuses steps whose answer was right, and `strict_compile=True` stops those too:

- a float that is always whole, looked up among ints or stored with them: `x // 1 in {12, 24}`, or a `term` that is only ever `12.0`;
- an int that is only ever 0 or 1, used with a list, set or dict of bools: `{True: 5, False: 6}[k]` (write `{1: 5, 0: 6}[k]`);
- text that is only used to raise an error, and `repr` of a plain text, such as `repr("abc")`;
- a float stored or looked up on a path that never runs;
- a list or set that starts with ints and gets its first float from an `append` or `add` written below the store or lookup (start it with a float).

`~` on an array is not refused: `amounts[~flags]` compiles. A function you compile yourself with `@njit` is left alone, wrong answers included; use `@helper`. The same constructs inside a `lambda` given to `map`, `filter` or `sorted` are not seen, so write those as a loop; the `mode_divergence` [check](checks.md#finding-a-step-that-compiles-to-another-answer) reports them.

## What a kernel answers differently

Beyond the refused constructs above, numba computes a few things differently from Python, without a warning. This is the list we know of:

| You write | Python | Kernel | Write instead | Reported by |
|---|---|---|---|---|
| an int or money result past int64: `n * 4_000_000_000` | an error | wraps to a wrong number | bound the inputs, or compute in a float | DCD101 |
| `n ** k` of ints, with `k < 0` or a result past int64 | `0.5`, or a big int | an error | `float(n) ** k` | DCD101, DCD505 |
| `int(x)`, `round(x)`, `math.floor(x)` of a float past int64 | a big int | an error | keep it a float | |
| an int past 2^53 beside a float, or divided: `n > x`, `n / 3`, `round(n, -1)` | exact | rounded to a float first | compare it with an int; divide with `//` and `%` | DCD105 for the `/` |
| `round(n, 2)` of an int, where `n * 100` is past 2^53 | `n` | can be off in the last digit: 432109876543211.06 for 432109876543211. An error if the output is an `int` | `n`: an int has no decimals to round | |
| `math.log(0.0)`, `math.sqrt(-1.0)`, `math.exp(1000.0)` | an error | `-inf`, `nan`, `inf` | guard the input: `math.log(x) if x > 0 else 0.0` | DCD106, DCD108 |
| `np.sqrt(x) / y` with `y` 0: a numpy result divided by zero | `inf` or `nan` | an error | guard the divisor: `... / y if y != 0 else 0.0` | DCD104, DCD505 |
| `sum()` of floats, `x ** 2` | | the last digit may differ | test it with a tolerance, not `==` | DCD107 for the `==`; DCD505 if it shows |
| `not not k` of a number, used as a value | `True` | `k` | `bool(k)` | DCD505 |
| `np.int64(x)`, `np.uint8(x)` and the like, of NaN or a number too large | an error | a wrong int | `int(x)` | DCD110 |
| `n >> 64` with `n = -8` | -1 | 0 | shift by less than 64 | DCD505 |
| `np.fmod(5, -3)` of ints | 2 | 5 | `np.fmod(float(n), -3)` | DCD505 |
| `np.median` of an array with a NaN | `nan` | a number | test `np.isnan(a).any()` first | DCD505 |
| `sorted([a, b, c])` or `list.sort()` with a NaN | an order that depends on where the NaN was | another order | `np.sort(np.array([a, b, c]))`, which puts a NaN last | DCD505 |
| `x in [x, 1.0]`, `{x, x}`, `[x] == [x]` with `x` NaN | the same object, so equal | a NaN equals nothing | test `math.isnan(x)` first | DCD505 |
| `np.power(2, -1)` of ints | an error | 0 | `float(n) ** k` | |
| `a += b` of arrays of unequal length | an error | wrong values | check the lengths first | |
| `y = True` on one path and `y = 2` on another | keeps each | an int on both | one type per name | DCD505 |
| `[amount, x] == [x, amount]` with a `Currency` and a float | compares by value | `False` | compare the items | DCD505 |
| `str(n)` of an int just below a power of ten, from 999,999,999,999,998 up | exact | one character too many | compare the number | |

The codes are [checks](checks.md). DCD505 is `mode_divergence`, which runs your compiled steps both ways and shows a record where they differ. It is not in the standard set, so [turn it on](checks.md#finding-a-step-that-compiles-to-another-answer). To compare the engines on your own data, use [`assert_equivalent`](debugging-and-testing.md#testing-a-flow).

A NaN is below no limit and above none, so a rule after `math.sqrt(-1.0)` takes its `else` arm. When you test an edge record, run it on the compiled engine too.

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
