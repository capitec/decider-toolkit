---
icon: lucide/bug
---

# Debugging and testing

When a record gets an answer you did not expect, you want to see what each step produced for it, change a value and watch the rest follow. When the answer is right, you want a test that keeps it right in every execution mode. `describe` shows the shape of a flow, a debug `Session` steps through a run, and `decikit.lab.testing` holds the assertions for your test suite.

## Example

```python
import polars as pl
from decikit.pipeline import flow, param
from decikit.lab import describe


def disposable_income(net_income: float, expenses: float) -> float:
    return net_income - expenses


def affordability_ratio(disposable_income: float, instalment: float) -> float:
    return disposable_income / instalment


def affordable(affordability_ratio: float, min_ratio: float = param(3.5)) -> bool:
    return affordability_ratio >= min_ratio


pipeline = flow(disposable_income, affordability_ratio, affordable, name="afford")
df = pl.DataFrame({"net_income": [9200.0, 4100.0, 15000.0], "expenses": [3100.0, 1500.0, 6000.0],
                   "instalment": [1200.0, 800.0, 2500.0]})

for n in describe(pipeline).nodes:                 # the static shape, nothing runs
    print(n.path, n.inputs, n.outputs)

s = pipeline.session(df)                           # paused before anything runs
s.break_at("afford/affordable")
s.resume()
print(s.value("affordability_ratio").to_list())
s.set("affordability_ratio", [5.0, 3.6, 3.0])      # what-if: one value per row
s.resume()                                         # returns None: the run finished
print(s.output()["affordable"].to_list())
```

```text
afford () ()
afford/disposable_income ('net_income', 'expenses') ('disposable_income',)
afford/affordability_ratio ('disposable_income', 'instalment') ('affordability_ratio',)
afford/affordable ('affordability_ratio',) ('affordable',)
[5.083333333333333, 3.25, 3.6]
[True, True, False]
```

## How it works

1. `describe(pipeline)` returns every node with its path, inputs and outputs, plus the edges between them. It is a pydantic model, so `model_dump_json()` gives the form editors read.
2. `pipeline.session(df)` opens a `Session`. Each command runs synchronously and returns the `Checkpoint` it stopped at, or `None` when the run is over.
3. `break_at` takes a node path, a path prefix, or a predicate on the checkpoint. `pipeline.walk()` lists the paths of a pipeline's steps, parents first; `replace` and `delete` take the same paths. `step()` moves one node, `step_into()` enters a branch arm or loop iteration, `rewind(path)` goes back.
4. `value(name)` reads a column as a polars Series, and `value("name@path")` reads the version one node wrote. `set` overrides a value from here on, and the override is recorded as produced by `override@<path>`.
5. `output()` is the frame `run` would have returned, with overrides applied.

## Modes and checkpoints

A session opens in interpreted mode unless you pass `engine=`. Interpreted and stepped pause at every node. Fused runs several steps in one compiled kernel, so it pauses only at kernel boundaries, and values used only inside a kernel are never stored. To see inside, open the session with `engine="stepped"`.

```python
s = pipeline.session(df, engine="fused")
s.break_at("afford/affordable")
s.resume()
s.value("disposable_income")    # KeyError: computed inside the fused kernel and never stored
```

## Editing mid-run

`s.replace(path, new_step)` and `s.delete(path)` swap code while the session is open and re-run only what the change affects. `s.reload(edited_pipeline)` does the same for a whole edited pipeline, which suits a notebook.

!!! warning "Steps that update an input column"
    `replace`, `delete` and `reload` refuse a pipeline in which a step reads and rewrites one of its own input columns. Compute the value in a step first and the edit works.

## Testing a flow

Test through the engine, not by calling the step functions. Only a run proves that the pipeline wires, validates its params and gives the same answer in every mode. `assert_equivalent` runs the flow on every engine, per record, and through a session, and raises naming the engine and row if anything differs.

```python
# tests/test_credit.py
import polars as pl
from decikit.pipeline import flow, param
from decikit.lab.testing import assert_equivalent


def ratio(income: float, debt: float) -> float:
    return debt / income if income > 0 else 1.0


def approved(ratio: float, limit: float = param(0.4)) -> bool:
    return ratio <= limit


pipeline = flow(ratio, approved, name="credit")


def test_every_mode_agrees():
    df = pl.DataFrame({"income": [1000.0, 800.0, 0.0], "debt": [500.0, 100.0, 50.0]})
    out = assert_equivalent(pipeline, df)
    assert out["approved"].to_list() == [False, True, False]   # assert exact answers
```

`corpus(pipeline)` builds boundary-value frames (zero, negative, null, rounding ties) to feed the same assertion. `no_recompile()` fails a block if numba compiles anything, which pins down that retuning params reuses the compiled kernel. The first test run compiles kernels and is slow; numba caches them on disk.

## Next

- [Decision tracing](tracing.md) records per-record evidence from production runs, with no session.
- [Checks](checks.md) find risky code before you test it.
- [Debug internals](../../architecture/engine/debug.md) and [Lab: testing](../../architecture/lab/testing.md) cover how the session and the helpers work.
