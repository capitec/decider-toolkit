---
icon: lucide/workflow
---

# Production Pipeline

Turn plain Python functions into a decision with `decikit.pipeline`. Each function is a step that reads its arguments by name and writes its own name, so steps wire themselves; the same pipeline runs over a whole table or one record at a time, with policy values kept in versioned params.

```python title="Example: an affordability check"
import polars as pl
from decikit.pipeline import flow, param

def ratio(income: float, debt: float) -> float:                             # (1)!
    return debt / income

def affordable(ratio: float, limit: float = param(0.4)) -> bool:            # (2)!
    return ratio <= limit

pipeline = flow(ratio, affordable, name="afford")

df = pl.DataFrame({"income": [1000.0, 500.0], "debt": [200.0, 400.0]})
print(pipeline.run(df))                                                     # (3)!

exe = pipeline.compile("fused")                                             # (4)!
print(exe.run({"income": 1000.0, "debt": 200.0}))
```

1. **Steps.** Each function is a step: its name is the value it writes and its arguments are the values it reads.
2. **Wiring and params.** `affordable` receives the value that `ratio` wrote, without anyone declaring the connection. `limit` is a `param`, a policy value from a versioned params document, so you can change it without touching the code.
3. **Run a table.** A frame in gives a frame out, with an `affordable` column added.
4. **Serve one record.** Compile once, then a dict in gives a dict out with the same answers. `"fused"` is the fastest option and is what `decikit serve` uses.

## Composing steps

Steps combine into larger steps:

| Construct | What it does |
|---|---|
| `flow(a, b, c)` | runs steps in the order written |
| `dag(...)` | runs steps in dependency order |
| `branch(cond, a, b)` | each row takes one of two arms |
| `loop(cond, body)` | repeats a body per row while a condition holds |

## Next

Start the [Production Pipeline guide](../guides/pipeline/index.md), or jump to [Steps and params](../guides/pipeline/steps-and-params.md), [Projects and serving](../guides/pipeline/projects-and-serving.md) or the [loan granting walkthrough](../guides/pipeline/walkthroughs/loan-granting-and-pricing.md).
