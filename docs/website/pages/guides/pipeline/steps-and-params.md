---
icon: lucide/footprints
---

# Steps, params and run

Write each calculation as a plain function, wire the functions into a pipeline by name, keep the policy numbers in a params document, and run the result over a frame or one record at a time. Start here: everything else in the pipeline guides builds on this page.

## Example

```python
import polars as pl
from decikit.pipeline import flow, missing_as, param

def disposable(income: float, expenses: float = missing_as(0.0)) -> float:
    return income - expenses

def dti(debt: float, income: float) -> float:
    return debt / income

def limit(disposable: float, dti: float, multiple: float = param(3.0, ge=0.0, le=10.0)) -> float:
    return disposable * multiple * (0.5 if dti > 0.5 else 1.0)

credit = flow(disposable, dti, limit, name="credit")
df = pl.DataFrame({"income": [1000.0, 2000.0], "expenses": [400.0, None], "debt": [600.0, 500.0]})
print(credit.run(df))
```

```text
shape: (2, 4)
┌────────┬──────────┬───────┬────────┐
│ income ┆ expenses ┆ debt  ┆ limit  │
│ ---    ┆ ---      ┆ ---   ┆ ---    │
│ f64    ┆ f64      ┆ f64   ┆ f64    │
╞════════╪══════════╪═══════╪════════╡
│ 1000.0 ┆ 400.0    ┆ 600.0 ┆ 900.0  │
│ 2000.0 ┆ null     ┆ 500.0 ┆ 6000.0 │
└────────┴──────────┴───────┴────────┘
```

## How it works

1. **A function is a step.** Its name is the name it writes (`limit`), its arguments are the names it reads, and its annotations give the types. Every argument and output needs one, and a step reads a value at the type its writer declares; otherwise a `WiringError` lists each problem and what to write. The functions stay plain Python, so you can unit test them directly.
2. **Wiring is by name.** `limit` reads `disposable` and `dti`, so it runs after the steps that write them. Input columns are anything no step writes (`income`, `expenses`, `debt`).
3. **Outputs are what nothing reads.** `disposable` and `dti` are intermediates and are left out of the result. `limit` is read by nothing, so it is the output. Keep an intermediate with `credit.emit("dti")`, or remove a column with `credit.drop("expenses")`.
4. **`param()` marks policy.** `multiple` is a number you tune, not data. It has a default and constraints (`ge`, `le`, and any other pydantic `Field` keyword).
5. **`missing_as(0.0)`** fills a null `expenses` with `0.0` before the step sees it. That is why the second row still has a limit. An argument with no default is required, and a null in it raises `MissingInputError`. Annotate it `float | None` instead if the step should see the `None`.

## Params

`parameters()` is the schema of every param by step path. `defaults()` turns it into a complete params document, which nests one level per path segment. Edit it, or write your own, and pass it to `run`:

```python
print(credit.parameters().defaults())
params = {"credit": {"limit": {"multiple": 2.0}}}
print(credit.run(df, params=params)["limit"].to_list())
```

```text
{'credit': {'limit': {'multiple': 3.0}}}
[600.0, 4000.0]
```

The document is validated once, before any row runs. A value outside the constraints, or a misspelt step path, raises `ParamsError` with a suggestion:

```text
invalid params (affects 2 rows):
credit/limit: param 'multiple': Input should be less than or equal to 10 (got 50.0)

params document: no step with params at 'credit/limt'. Did you mean 'credit/limit'? ...
```

Treat a validated document as immutable: to change a value, pass a new dict. Request data is never a param. If a record carries a column named like a param, it is ignored with a warning. Other `param()` options (`required=True`, `shared_key=`, `on_invalid=`) and table-valued params are covered in [Parameter tables](parameter-tables.md) and [Steps and IR](../../architecture/steps-and-ir.md).

## Flow and dag

`flow` runs its members in the order written. When two steps write the same name, the later one wins for everything after it, which is how you write a waterfall of a base value, then caps and floors:

```python
from decikit.pipeline import step

def base(income: float) -> float:
    return income * 3

@step(output="base", name="cap_base")
def cap(base: float, ceiling: float = param(5000.0)) -> float:
    return min(base, ceiling)

print(flow(base, cap, name="limits").run(pl.DataFrame({"income": [1000.0, 4000.0]}))["base"].to_list())
```

```text
[3000.0, 5000.0]
```

Order is execution order. A flow that reads a name before the step that writes it raises `WiringError` when it is wired, before any data is read. `dag` sorts its members by dependency, so the order you write them in does not matter. Each name then has exactly one writer.

```python
from decikit.pipeline import dag

def affordable(ratio: float, max_ratio: float = param(0.4)) -> bool:
    return ratio <= max_ratio

def ratio(debt: float, income: float) -> float:
    return debt / income

small = pl.DataFrame({"income": [10.0], "debt": [2.0]})
print(dag(affordable, ratio, name="d").run(small)["affordable"].to_list())
```

```text
[True]
```

Use `flow` for waterfalls and anything where order carries meaning. Use `dag` for independent calculations you would rather not order by hand.

## Run and compile

`run(df)` takes a polars frame and returns a frame: the input columns plus every output. `run(record)` takes a dict and returns a dict. `pipeline.run(...)` binds the pipeline again on every call. For anything repeated, such as a request handler, compile once and keep the `Executable`. It caches validated params and compiled kernels, and is safe to call from many threads:

```python
exe = credit.compile()
print(exe.run({"income": 1000.0, "debt": 600.0}))
print(exe.run({"income": 1000.0, "debt": 600.0}, params))
```

```text
{'income': 1000.0, 'debt': 600.0, 'limit': 1500.0}
{'income': 1000.0, 'debt': 600.0, 'limit': 1000.0}
```

Note that a record call takes the params document as its second argument, while a frame call uses `params=`. `compile()` picks the default engine, which is fused. Modes, fallbacks and the other engines are in [Compiled modes and fallback](compile-and-fallback.md).

## Common mistakes

!!! warning "A bare default is refused"
    `client_total: float = 0.0` is ambiguous, so the step cannot be built. Write `param(0.0)` for a tunable value or `missing_as(0.0)` to fill nulls.

!!! warning "Reading a name before it is written"
    In a `flow`, a step that reads `ratio` before the step that writes it raises `WiringError`. Move the writer earlier, or use `dag`.

!!! warning "Input frame already has an output column"
    If the frame has a column the pipeline writes, `run` raises `EngineError` so neither value silently hides the other. Drop or rename the column, or `relabel(writes=...)` the step.

## Next

- [Branches, loops and frame steps](branches-loops-frames.md): different logic per row, iteration and whole-frame work.
- [Types, text, money and nested data](types-and-money.md): `Text`, `Currency`, `Decimal`, list and struct columns.
- [Steps and IR](../../architecture/steps-and-ir.md) and [Engine wiring](../../architecture/engine/wiring.md): how steps lower to IR and how names are resolved.
