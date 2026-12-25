---
icon: lucide/workflow
---

# Production Pipeline

Turn plain Python functions into a decision that runs over a whole table or one record at a time.


```python
import polars as pl
from decikit.pipeline import flow, param

def ratio(income: float, debt: float) -> float:
    return debt / income

def affordable(ratio: float, limit: float = param(0.4)) -> bool:
    return ratio <= limit

pipeline = flow(ratio, affordable, name="afford")

df = pl.DataFrame({"income": [1000.0, 500.0], "debt": [200.0, 400.0]})
print(pipeline.run(df))                                   # a frame in, a frame out

exe = pipeline.compile("fused")                           # compile once for serving
print(exe.run({"income": 1000.0, "debt": 200.0}))         # a dict in, a dict out
```

```text
shape: (2, 3)
┌────────┬───────┬────────────┐
│ income ┆ debt  ┆ affordable │
│ ---    ┆ ---   ┆ ---        │
│ f64    ┆ f64   ┆ bool       │
╞════════╪═══════╪════════════╡
│ 1000.0 ┆ 200.0 ┆ true       │
│ 500.0  ┆ 400.0 ┆ false      │
└────────┴───────┴────────────┘
{'income': 1000.0, 'debt': 200.0, 'affordable': True}
```

**How it works**

1. **Steps.** Each function is a step: its name is the value it writes and its arguments are the values it reads.
2. **Wiring.** Steps connect by name, so `affordable` receives the value that `ratio` wrote. Nobody declares the connection.
3. **Params.** `limit` is a `param`: a policy value that comes from a versioned params document instead of the data, so you can change it without touching the code.
4. **Running.** The same pipeline runs over a table or a single record and gives the same answers. Compiling with `"fused"` is the fastest option and is what `decikit serve` uses. numba computes a few things differently from Python: see [What a kernel answers differently](../guides/pipeline/compile-and-fallback.md#what-a-kernel-answers-differently).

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
