---
icon: lucide/route
---

# Decision tracing

A decision trace answers "why did record 1 get this answer" after the fact, from a production or batch run, without a debugger. Pass a `TraceSink` to `run` and every step that ran for every record leaves an event. Tracing is off by default, and a compiled kernel without a sink has no trace code in it.

## Example

```python
import polars as pl
from decikit.pipeline import branch, flow, param, step
from decikit.lab.trace import TraceSink


@step(id="a1b2c3d4e5f6")
def disposable_income(net_income: float, expenses: float) -> float:
    return net_income - expenses


@step(id="0badc0ffee01")
def is_private(sector_code: int) -> bool:
    return sector_code == 1


@step(output="limit", id="5e5e5e5e5e01")
def private_limit(disposable_income: float, multiple: float = param(3.0)) -> float:
    return disposable_income * multiple


@step(output="limit", id="5e5e5e5e5e02")
def public_limit(disposable_income: float, multiple: float = param(2.0)) -> float:
    return disposable_income * multiple


pipeline = flow(disposable_income,
                branch(is_private, private_limit, public_limit, modifies=["limit"], name="by_sector"),
                name="limit")
df = pl.DataFrame({"net_income": [9200.0, 4100.0], "expenses": [3100.0, 1500.0], "sector_code": [1, 2]})

sink = TraceSink()
out = pipeline.compile("fused").run(df, trace=sink)
print(out["limit"].to_list(), sink.status())
for e in sink.events():
    print(e.kind.name, e.origin.path, e.origin.id, "arm", e.arm, "rec", e.record)
```

```text
[18300.0, 5200.0] {'delivered': 6, 'dropped': 0, 'failed': 0, 'errors': 0}
STEP limit/disposable_income a1b2c3d4e5f6 arm None rec 0
STEP limit/disposable_income a1b2c3d4e5f6 arm None rec 1
STEP limit/by_sector/is_private 0badc0ffee01 arm None rec 0
STEP limit/by_sector/private_limit 5e5e5e5e5e01 arm 0 rec 0
STEP limit/by_sector/is_private 0badc0ffee01 arm None rec 1
STEP limit/by_sector/public_limit 5e5e5e5e5e02 arm 1 rec 1
```

## How it works

1. `run(df, trace=sink)` fills the sink. Tracing never changes the answer.
2. Each `TraceEvent` has a `kind`, a `record` (the row index, always 0 for a single-record `run`), the `arm` of the branch and the `iteration` of the loop it ran in.
3. `origin` is the step's durable `id`, plus the `path` and `source` it had at capture time. The id is what keeps a month-old trace pointing at the right step after a rename or a move.
4. Events say which logic decided, not what the data was. Pair them with the request and response you already log.

You do not invent ids. `decikit ids` writes one into every step and named composite that lacks one, and refuses to run on a dirty git tree so the change is one reviewable diff. The `durable_ids` [check](checks.md) lists what is still missing.

Interpreted and stepped modes also emit `BRANCH_ARM` and `LOOP_ITERATION` events. Fused kernels put the arm and iteration on the `STEP` event instead, so read them from `STEP` events if your code must work in every mode.

## Adapters

The toolkit emits evidence. It does not store or redact it. An adapter is any object with `accept(events)`, and `TraceSink(adapter)` calls it as events arrive.

```python
class Audit:
    def accept(self, events):
        for e in events:
            print("audit", e.record, e.origin.id)

sink = TraceSink(Audit(), max_events=3)       # keep the first 3
pipeline.compile("fused").run(df, trace=sink)
print(sink.status())
```

```text
audit 0 a1b2c3d4e5f6
audit 1 a1b2c3d4e5f6
audit 0 0badc0ffee01
{'delivered': 3, 'dropped': 3, 'failed': 0, 'errors': 0}
```

`accept` runs on the request path, so keep it fast. An adapter that raises does not stop the run: the event counts as `failed`. `sample_rate=0.5` keeps every second event, which can leave a record's trace partial.

## Reading a decision back

Group events by `record`, then resolve each event's step against the current flow with `decikit.lab.resolve_step(describe(pipeline), StepRef(...))`. A durable id resolves even if the step was renamed. To see the values behind a decision, replay the record in a [debug session](debugging-and-testing.md): the trace tells you where to put the breakpoint.

!!! warning "One sink per run"
    A sink is not thread-safe, and it keeps every event in memory. Use one per `run` call and bound large batches with `max_events`.

## Next

- [Debugging and testing](debugging-and-testing.md) shows the values behind a decision.
- [Checks](checks.md) include `durable_ids`.
- [Decision traces](../../architecture/engine/trace.md) covers event packing, conservation checks (`TraceLossError`) and cost.
