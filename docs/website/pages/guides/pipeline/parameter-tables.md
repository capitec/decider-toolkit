---
icon: lucide/table
---

# Parameter tables

A parameter table is a param whose value is a list of rows: a fee ladder, a rate ladder by score, term caps. The rows live in the params document, so policy can change them per config version or per call. Adding, removing or editing rows never recompiles the pipeline. Only changing the columns does.

## Example

An initiation fee is a percentage of the loan, capped, and both step down by band:

```python
import polars as pl
from decikit.pipeline import ParamTable, flow, param_table
from decikit.lab.testing import no_recompile


def initiation_fee(amount: float,
                   bands: ParamTable = param_table(
                       {"floor": float, "rate": float, "cap": float},
                       default=[{"floor": 0.0, "rate": 0.15, "cap": 165.0},
                                {"floor": 1000.0, "rate": 0.10, "cap": 1050.0}])) -> float:
    fee = 0.0
    for i in range(len(bands.floor)):
        if amount >= bands.floor[i]:
            fee = min(amount * bands.rate[i], bands.cap[i])
    return fee


pricing = flow(initiation_fee, name="pricing")
df = pl.DataFrame({"amount": [500.0, 5000.0, 20000.0]})
exe = pricing.compile("fused")
print(exe.run(df)["initiation_fee"].to_list())

rows = pricing.parameters().defaults()["pricing"]["initiation_fee"]["bands"]
three = {"pricing": {"initiation_fee": {"bands": rows + [{"floor": 10000.0, "rate": 0.05, "cap": 1200.0}]}}}
with no_recompile():                      # raises if anything compiles
    print(exe.run(df, params=three)["initiation_fee"].to_list())
```

```text
[75.0, 500.0, 1050.0]
[75.0, 500.0, 1000.0]
```

## How it works

1. `param_table({column: type}, default=[...])` declares the table. Columns are `int`, `float` or `bool` (for strings, use a [decision table](trees-tables-scorecards.md) with `"rows": {"table": ...}`).
2. The step receives a namedtuple with one read-only numpy array per column: `bands.rate[i]`, `len(bands.floor)`. It is the same shape in every mode, so the loop compiles.
3. In the params document the table sits where a scalar would, under the step's path (`pricing/initiation_fee`), as one dict per row.
4. The second run adds a band. It reaches the kernel as data, so `no_recompile()` does not raise.

Calling the function directly passes the default table, so a bare unit test still works.

## Required and shared tables

`required=True` declares a table with no default rows, so every params document must supply them. `shared_key="term_caps"` reads the rows from the document's top-level `shared` entry instead, so several steps read one table that an editor changes once:

```python
import polars as pl
from decikit.pipeline import ParamTable, flow, param_table

CAPS = {"term": int, "max_amount": float}


def term_cap(term: int, caps: ParamTable = param_table(CAPS, required=True, shared_key="term_caps")) -> float:
    for i in range(len(caps.term)):
        if term <= caps.term[i]:
            return caps.max_amount[i]
    return 0.0


limits = flow(term_cap, name="limits")
params = {"shared": {"term_caps": [{"term": 24, "max_amount": 50000.0}, {"term": 60, "max_amount": 150000.0}]}}
print(limits.run(pl.DataFrame({"term": [12, 48, 72]}), params=params)["term_cap"].to_list())
```

```text
[50000.0, 150000.0, 0.0]
```

Steps that share a key must declare the same columns, so declare them once.

## Common mistakes

!!! warning "Bad rows fail before anything runs"
    Rows are checked when the params document arrives. A missing table, a missing or extra column, or a wrong type is a `ParamsError` naming the step, param, row and column. `pricing.parameters().validate(document)` returns the errors without running.

!!! warning "Pass a new document, don't edit one in place"
    The executable remembers the last document object it was given, so a mutated dict can return answers from the old rows.

## Next

- [Steps and params](steps-and-params.md): scalar `param()` declarations and the params document.
- [Projects and serving](projects-and-serving.md): versioned params documents in a config store.
- [Params architecture](../../architecture/engine/params.md): how table params are validated and bundled.
