---
icon: lucide/puzzle
---

# Extending the decider toolkit

The toolkit has a small number of extension points. Each is an ordinary Python class you subclass, and a subclass registers itself when it is defined. Reach for one when a document should load a step type of your own, or when a check, dataset or config store has to match your organisation.

## Example

A step type that loads from JSON like a tree or a table. Subclass `ConfigurableStep`, declare the document's fields and implement `to_ir`:

```python
from typing import Literal

import polars as pl
from decikit.pipeline import ConfigurableStep, Value, flow


def capped_markup(amount: float, rate: float, cap: float) -> float:
    return min(amount * rate, cap)


class CappedMarkup(ConfigurableStep):
    """A markup of `column` at `rate`, capped at `cap`; either can be a param."""

    type: Literal["capped_markup"] = "capped_markup"
    column: str
    rate: Value[float] = 0.1
    cap: Value[float] = 1000.0

    def to_ir(self, ctx):
        return ctx.call(self, capped_markup, inputs={"amount": self.column},
                        values={"rate": self.rate, "cap": self.cap})


fee = ConfigurableStep.load({"type": "capped_markup", "name": "fee", "column": "amount",
                             "rate": {"param": "fee_rate", "default": 0.15}, "cap": 165.0})
pricing = flow(fee, name="pricing")
df = pl.DataFrame({"amount": [500.0, 5000.0]})
print(pricing.run(df)["fee"].to_list())
print(pricing.parameters().defaults())
print(pricing.run(df, params={"pricing": {"fee": {"fee_rate": 0.02}}})["fee"].to_list())
```

```text
[75.0, 165.0]
{'pricing': {'fee': {'fee_rate': 0.15}}}
[10.0, 100.0]
```

## How it works

1. `type: Literal["capped_markup"]` is the tag a document names. The class registers under that tag and under its import path, and `load` only ever returns classes registered under `ConfigurableStep`, so a document cannot name arbitrary code.
2. The other fields are the document. Configs are frozen and forbid unknown fields, so a misspelt key is an error.
3. `ctx.call(self, fn, inputs=, outputs=, values=)` runs a plain function per row. `inputs` maps an argument to the column it reads, and `values` maps an argument to a `Value[T]` field.
4. A `Value[float]` field takes a literal, or a `{"param": ..., "default": ...}` reference. The reference becomes a param of the step, so retuning it never rebuilds anything.
5. Return `ctx.expand(self, flow(...))` instead to build a step type out of other steps.

## The other extension points

| Subclass | Registry root | What it adds |
|---|---|---|
| `Check` (`decikit.lab.checks`) | `decikit.checks` | a rule with its own `code` that `decikit check` runs; a one-off can be a function under `@checks.check(...)` |
| `ConfigStore` (`decikit.pipeline.config`) | `decikit.config_stores` | versions kept in a database or object store: implement `versions`, `read` and `_write`, then set `DECIKIT_CONFIG__TYPE` |
| `RequestHandler` | none | request handling, overridden in a project's `inference.py` |
| engine, `Metric`, `Plot`, `Block` | `decikit.engines`, `decikit.metrics`, ... | engines and experiment pieces |
| trace adapter | none | any callable taking a sequence of events, given to a `TraceSink` |

[Checks](checks.md), [projects and serving](projects-and-serving.md), [tracing](tracing.md) and [experiments](experiments.md) show each in use. The registry and the shared base classes are on the [foundation](../../architecture/foundation.md) architecture page.

## Shipping types in a package

A class defined in your project loads once its module is imported. To make it load for anyone who installs your package, declare an entry point in the group for its root:

```toml
[project.entry-points."decikit.steps"]
capped_markup = "credit_steps.steps:CappedMarkup"
```

The group names are `decikit.steps`, `decikit.checks`, `decikit.config_stores`, `decikit.engines`, `decikit.metrics`, `decikit.plots` and `decikit.blocks`. A tag resolves in order: the registry, then a built-in alias or a `module:Class` path, then the entry point. An unknown tag raises a `RegistryError` with a did-you-mean.

## Common mistakes

!!! warning "Pin the toolkit dependency"
    A bare `dependencies = ["decikit"]` in a plugin package can pull a different release than the one your project runs. Pin a compatible range.

!!! warning "Reusing a check code"
    Give each check a stable `code` with your own prefix and never reuse one, since suppressions refer to it.

## Next

- [Trees, tables and scorecards](trees-tables-scorecards.md) are the built-in configurable steps.
- [Steps and IR](../../architecture/steps-and-ir.md): what `to_ir` returns.
- [Foundation](../../architecture/foundation.md): the registry.
