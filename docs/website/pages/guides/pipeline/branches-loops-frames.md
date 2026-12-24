---
icon: lucide/git-branch
---

# Branches, loops and frame steps

Most decisions apply different rules to different records, repeat a calculation until it settles, or need data from outside the record. `branch` sends each row down one arm, `loop` repeats a body per row while a condition holds, `frame_step` hands a whole polars frame to your function, and `each` runs a small flow on every item of a list column. All of them are steps, so they nest inside each other and inside `flow` and `dag`.

## Example

```python
import polars as pl
from decikit.pipeline import branch, flow, param, step

def eligible(age: int, bureau_score: float) -> bool:
    return age >= 18 and bureau_score >= 600

@step(output="limit")
def full_limit(income: float, multiple: float = param(3.0)) -> float:
    return income * multiple

@step(output="limit")
def no_limit(income: float) -> float:
    return 0.0

offer = flow(branch(eligible, full_limit, no_limit, modifies=["limit"], name="by_eligibility"), name="offer")
applicants = pl.DataFrame({"age": [30, 16, 45], "bureau_score": [700.0, 720.0, 550.0],
                           "income": [1000.0, 800.0, 2000.0]})
print(offer.run(applicants))
print(offer.parameters().defaults())
```

```text
shape: (3, 4)
┌─────┬──────────────┬────────┬────────┐
│ age ┆ bureau_score ┆ income ┆ limit  │
│ --- ┆ ---          ┆ ---    ┆ ---    │
│ i64 ┆ f64          ┆ f64    ┆ f64    │
╞═════╪══════════════╪════════╪════════╡
│ 30  ┆ 700.0        ┆ 1000.0 ┆ 3000.0 │
│ 16  ┆ 720.0        ┆ 800.0  ┆ 0.0    │
│ 45  ┆ 550.0        ┆ 2000.0 ┆ 0.0    │
└─────┴──────────────┴────────┴────────┘
{'offer': {'by_eligibility': {'full_limit': {'multiple': 3.0}}}}
```

## How it works

1. `eligible` is the condition. A `bool` sends `True` rows to the first arm and `False` rows to the second.
2. Each arm is a step (or a whole `flow`) that writes `limit`. Both write the same name and type, which is required.
3. `modifies=["limit"]` lists the names the arms may change. Only those names leave the branch. Anything else an arm writes stays inside it.
4. The arms sit under the branch's path, so the param is at `offer/by_eligibility/full_limit` in the params document.

## Variations

**One arm.** With a single arm the other rows run nothing, and every `modifies` name keeps the value it had before the branch (from the input frame or an earlier step). With no earlier value the row gets a null.

```python
only = flow(branch(eligible, full_limit, modifies=["limit"], name="by_eligibility"), name="offer")
print(only.run(applicants.with_columns(limit=pl.Series([250.0, 500.0, 750.0])))["limit"].to_list())
```

```text
[3000.0, 500.0, 750.0]
```

**More than two arms.** An `int` condition picks arm `i`, which suits tiers and segments. A bare column name also works as a condition: `branch("on_card", card_fee, modifies=["fee"], ...)` reads the bool column `on_card`.

```python
def tier(bureau_score: float) -> int:
    return 0 if bureau_score >= 700 else 1 if bureau_score >= 600 else 2

@step(output="rate")
def prime(base: float = param(0.10)) -> float:
    return base

@step(output="rate")
def near_prime(base: float = param(0.15)) -> float:
    return base

@step(output="rate")
def sub_prime(base: float = param(0.22)) -> float:
    return base

pricing = flow(branch(tier, prime, near_prime, sub_prime, modifies=["rate"], name="by_tier"), name="pricing")
print(pricing.run(pl.DataFrame({"bureau_score": [720.0, 650.0, 500.0]}))["rate"].to_list())
```

```text
[0.1, 0.15, 0.22]
```

**A null condition.** A condition step declared `-> int | None` or `-> bool | None` that returns `None` for a row matches no arm, so the run raises `ValueError` naming the branch. `null_handling=` says what to do instead: `"otherwise"` runs the last arm (the false arm of a `bool`, or nothing for a single arm), and an arm's name runs that arm: `branch(tier, prime, near_prime, sub_prime, ..., null_handling="sub_prime")`. An unknown arm name is a `WiringError` when the branch is declared, and a flow file's `branch` node takes the same `null_handling:` key. It behaves the same in every mode and inside `each` and loop bodies. A loop's own condition is different: a null stops the loop.

**Loop.** `loop(condition, body, carries=[...], max_iterations=n)` runs `body` on each row while `condition` holds. The body must write every name in `carries`, and only the carries leave the loop. A row that reaches `max_iterations` stops there without an error.

```python
from decikit.pipeline import loop

def unpaid(balance: float) -> bool:
    return balance > 0.0

@step(output="balance")
def pay(balance: float, instalment: float, rate: float = param(0.01)) -> float:
    return balance * (1 + rate) - instalment

@step(output="months")
def tick(months: int) -> int:
    return months + 1

repay = loop(unpaid, flow(pay, tick, name="month"), carries=["balance", "months"], max_iterations=360, name="repay")
loans = pl.DataFrame({"balance": [1000.0, 0.0, 1000.0], "instalment": [100.0, 50.0, 5.0], "months": [0, 0, 0]})
print(flow(repay, name="loan").run(loans)["months"].to_list())
```

```text
[11, 0, 360]
```

The first row pays off in 11 months. The second starts at zero, so the body never runs. The third never pays off (5 a month does not cover the interest) and stops at 360.

**Frame steps.** Work that needs the whole frame, such as a join, a group-by or a batch model, is a `DataFrame -> DataFrame` function. Declare the columns it reads and writes, so wiring errors surface when you build the pipeline. Scalar steps around it still compile.

```python
from decikit.pipeline import frame_step, missing_as

HISTORY = pl.DataFrame({"client_id": [1, 2, 3], "prior_defaults": [2, 0, 1]})

@frame_step(reads=["client_id"], writes=["prior_defaults"])
def join_history(df: pl.DataFrame) -> pl.DataFrame:
    return df.join(HISTORY, on="client_id", how="left")

def risky(prior_defaults: int = missing_as(0)) -> bool:
    return prior_defaults > 0

screen = flow(join_history, risky, name="screen")
print(screen.run(pl.DataFrame({"client_id": [1, 2, 4]}))["risky"].to_list())
```

```text
[True, False, False]
```

Client 4 has no history, so the join gives a null that `missing_as(0)` fills.

**Per-item rules with `each`.** `each(column, child_flow, name=...)` runs a flow on every item of a list-of-structs column. The child reads each item's fields, and its outputs are added to the item as new fields. A null list counts as empty.

```python
from decikit.pipeline import each

def heavy(weight: float = missing_as(0.0), heavy_kg: float = param(20.0)) -> bool:
    return weight > heavy_kg

def surcharge(heavy: bool, weight: float = missing_as(0.0), per_kg: float = param(1.5)) -> float:
    return weight * per_kg if heavy else 0.0

order = flow(each("items", flow(heavy, surcharge, name="item"), name="items"), name="order")
orders = pl.DataFrame({"order_id": [1, 2], "items": [[{"weight": 5.0}, {"weight": 25.0}], []]})
print(order.run(orders)["items"].to_list())
```

```text
[[{'weight': 5.0, 'heavy': False, 'surcharge': 0.0}, {'weight': 25.0, 'heavy': True, 'surcharge': 37.5}], []]
```

The child's params move up to the `each` step's own path (`order/items`), so two child steps cannot share a param name.

## Common mistakes

!!! warning "A branch condition that reads what an arm writes"
    If the condition reads an input column `balance` and an arm writes `balance`, wiring is refused with a `WiringError`, because the two would see different values. Compute the flag in an earlier step, or write the new value under a new name.

!!! warning "bool and int conditions are not interchangeable"
    A `bool` sends `True` to arm 0, but the `int` `1` picks arm 1. A condition value with no matching arm raises `ValueError` in every mode, and a null condition (a step returning `None`) matches none unless the branch sets `null_handling`.

!!! warning "A frame step sees one row when `run` takes a record"
    A record run goes through a one-row frame, so a group-by over the batch sums one record. Keep cross-record aggregates precomputed upstream or in a lookup the step joins.

!!! warning "A missing value has no type in a frame step unless you declare one"
    A record's `None`, like a column that is null on every row, reaches a frame step as polars' `Null` type, on which `.str` and `.dt` functions raise, as does a join on the column. Declare the type, as in `reads={"code": str}`, and they give null.

## Next

- [Types, text, money and nested data](types-and-money.md): `Text`, `Currency`, nested columns and `each` inside kernels.
- [Compiled modes and fallback](compile-and-fallback.md): which branches and loops pack into one kernel.
- [Steps and IR](../../architecture/steps-and-ir.md): how branches, loops and frame steps lower to IR.
