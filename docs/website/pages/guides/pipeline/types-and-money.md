---
icon: lucide/coins
---

# Types, text, money and nested data

A step's annotations decide how each value is stored and whether a compiled kernel can hold it. Plain `float`, `int` and `bool` always compile. `decikit.types` adds `Currency` and `Decimal` for exact money, `Text` for strings you test, and `Struct` and `Columnar` for nested columns.

## Example

Floats cannot hold most decimal amounts exactly (`0.1 + 0.2` is `0.30000000000000004`). `Currency` is a fixed-point number with four decimal places, stored as an int64 count of 0.0001 units.

```python
import polars as pl
from decikit.pipeline import flow, param
from decikit.types import Currency, decimal
from decikit.types.decimal import Rounding

def instalment(principal: Currency, rate: float = param(0.1275), months: int = param(12)) -> Currency:
    return decimal.round(principal * (1 + rate) / months, 2, mode=Rounding.HALF_EVEN)

def fee(instalment: Currency, floor: Currency = param(Currency(5, 5000))) -> Currency:
    return max(instalment, floor) + Currency(1, 2500)

loan = flow(instalment, fee, name="loan")
priced = loan.compile()
print(priced.run({"principal": "1000.50"}))
print(loan.parameters().defaults())
print(priced.run(pl.DataFrame({"principal": [1000.5, 2.5]}).with_columns(pl.col("principal").cast(pl.Decimal(18, 2)))))
```

```text
{'principal': '1000.50', 'fee': Currency('95.2600')}
{'loan': {'instalment': {'rate': 0.1275, 'months': 12}, 'fee': {'floor': '5.5000'}}}
shape: (2, 2)
┌───────────────┬───────────────┐
│ principal     ┆ fee           │
│ ---           ┆ ---           │
│ decimal[18,2] ┆ decimal[38,4] │
╞═══════════════╪═══════════════╡
│ 1000.50       ┆ 95.2600       │
│ 2.50          ┆ 6.7500        │
└───────────────┴───────────────┘
```

## How it works

1. **Annotate money as `Currency`.** A step reads and returns the toolkit's `Decimal` values in every mode. Inside a compiled kernel they stay int64, so money costs about what an int does and the step does not fall back.
2. **Inputs are flexible.** A record may carry a `str`, `int`, `float`, `Decimal` or `decimal.Decimal` for a money input, and a frame a polars `Decimal`, integer, float or text column. All of them are converted as `Currency(x)` converts them. A float or text column is converted one value at a time (a few µs a row), so cast a large one in the frame, as above. A step is stricter: one declared `-> Currency` returns a `Currency` or an `int`, never a float or text, so write `Currency(x)` where a ratio becomes money. A money field of a returned `TypedDict` takes an amount, an `int` or a `float` of no more decimals than its scale, and is refused rather than rounded: write `Currency(x)` or `Decimal(x, 2)` there too.
3. **Outputs are exact.** A money output is a `Decimal` object in a record and a `Decimal(38, 4)` column in a frame.
4. **Params keep their digits.** A `Currency` param shows in the params document as a string (`'5.5000'`), and you can set it as `"20"` or `"20.0000"`.
5. **Round explicitly.** `decimal.round(d, digits, mode)` takes `Rounding.HALF_UP` (the default), `HALF_EVEN` or `DOWN`. The built-in `round(d, n)` is an error on a `Decimal`.

## Decimal arithmetic

`Currency` is a `Decimal` at scale 4. `Decimal[p, s]` sets another precision and scale, with `p` at most 19 because the count is an int64.

```python
from decikit.types import Decimal

print([Currency("2.675"), Currency(2, 6500), Decimal(2.675, 2), Decimal("2.675", 2)])
a = Decimal("2.50")
print([a * Decimal("0.05"), a + 1, Currency(100) * 0.0175])
```

```text
[Currency('2.6750'), Currency('2.6500'), Decimal('2.67'), Decimal('2.68')]
[Decimal('0.12'), Decimal('3.50'), Decimal('1.7500')]
```

- A float is rounded from its exact binary value (`Decimal(2.675, 2)` is 2.67). A string is rounded from its digits (2.68). Pass strings when the digits matter.
- `+ - * /` between decimals give the larger scale and round half-even once per operation. An `int` counts as whole units.
- A float may multiply or divide a decimal, but `d + 1.5` and `1.5 / d` are errors. Use `float(d)` when you need a ratio.

## What an input accepts

Every value that enters a pipeline is held to its declared type, by one set of rules for a record, a frame, an item of an `each`, a nested field and what a step returns. A value the type does not take is an error that names it. It is never read as something else.

| Declared | Accepts | Refuses |
|---|---|---|
| `float` | any number or bool | text, dates |
| `int` | a whole number: `7`, `7.0`, `True` | `7.5`, NaN, a number past 2**63 - 1, text, dates |
| `bool` | a bool, or a number (0 is `False`) | text, `"False"` included |
| `Currency`, `Decimal[p, s]` | a decimal, an int, a float or text | a bool, NaN, an amount too large for its int64 |
| `str`, `Text`, a `Literal` of strings | text | a number or a bool: 71 no longer says whether it was `"0071"` |
| `date`, `datetime` | itself; a date is its midnight, and a midnight its date | any other time for a `date`, text (serving reads ISO text first) |

```python
def region(postal: str) -> str:
    return "north" if postal.startswith("00") else "other"

flow(region).compile().run({"postal": 71})
```

```text
ArrowKindError: input 'postal' is declared str but got int 71; convert it, or declare the type the data has
```

## Text

Annotate a string input `Text` instead of `str` and the step stays in the kernel. `==`, `!=`, `len`, `in`, `startswith` and `endswith` compile. Anything else (`.upper()`, slicing, f-strings) needs `str`, and that step runs in Python with a one-time `FallbackWarning`.

```python
from decikit.types import Text

def government(employer: Text | None, prefix: str = param("GOV")) -> bool:
    return employer.startswith(prefix) or "DEPT" in employer

emp = flow(government, name="emp").compile()
print(emp.run(pl.DataFrame({"employer": ["GOV HEALTH", "acme", "TRANSPORT DEPT", None]}))["government"].to_list())
```

```text
[True, False, True, False]
```

A null is not a string: it equals nothing, has no prefix, and `len` reads it as 0. Declare `Text | None` to accept one. A plain `Text` input treats a null as missing and raises `MissingInputError`.

## Nested columns

`Columnar[Item]` reads a list-of-structs column as one flat array per field, which suits heavy per-item work. `Struct[Item]` reads a struct column as one record per row. `Item` is a `TypedDict`.

```python
from typing import TypedDict
from decikit.types import Columnar

class Item(TypedDict):
    price: float
    qty: int

def basket(items: Columnar[Item]) -> float:
    total = 0.0
    for j in range(len(items.price)):
        total += items.price[j] * items.qty[j]
    return total

baskets = flow(basket, name="p").compile()
items = [[{"price": 2.0, "qty": 3}, {"price": 5.0, "qty": 1}], [], [{"price": 4.0, "qty": 2}]]
print(baskets.run(pl.DataFrame({"items": items}))["basket"].to_list(), baskets.fallbacks())
```

```text
[11.0, 0.0, 8.0] {}
```

A field that is itself a list or struct cannot be held, and binding raises a `TypeError`. Read such a column as `list[dict]` instead; it runs in Python with the same answers. To run a small flow on every item and add fields to it, see `each` in [Branches, loops and frame steps](branches-loops-frames.md).

## Common mistakes

!!! warning "int64 wraps silently in a kernel"
    A decimal or `int` result outside int64 raises `OverflowError` in the interpreted engine but wraps in a compiled kernel, so the two disagree. Treat any product that can reach 9.2e18 as a bug, and accumulate large running totals in `float64`. The `int64_overflow` [check](checks.md) flags the risky ones.

!!! warning "Two scales for one column"
    Two steps that read one input column at different scales (`Currency` and `Decimal[18, 2]`) raise a `WiringError`. An input column has one type.

!!! warning "str steps leave the kernel"
    A step that reads or writes `str`, `date` or `list[dict]` still gives the right answer, but it runs row by row in Python. `fallbacks()` names the step and the reason.

## Next

- [Compiled modes and fallback](compile-and-fallback.md): what compiles, what falls back, and how to accept it.
- [Steps, params and run](steps-and-params.md): the params document and `run`.
- [Foundation](../../architecture/foundation.md) and [Engine kernels](../../architecture/engine/kernels.md): how types are stored and lowered into kernels.
