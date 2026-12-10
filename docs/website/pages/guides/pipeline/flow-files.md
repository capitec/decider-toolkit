---
icon: lucide/file-json
---

# Flow files

A flow file states a pipeline's structure in YAML or JSON: which steps run, in what order, inside which branches and loops. The steps stay plain Python functions in a components module, and tree, table and scorecard documents stay in the config version. Use a flow file when people who review policy want to read the shape of a decision without reading Python.

## Example

This pipeline computes a debt ratio, sets a limit from a decision table when the applicant is eligible, and caps it. Three files in one folder.

`flow.yaml`:

```yaml
flow: credit
components: components
steps:
  - step: debt_ratio
  - branch: offer
    when: eligible                       # a component, run as the condition
    modifies: [limit]
    then: [{step: limit_band}]           # a document, named in `documents`
    else: [{step: no_offer}]
  - branch: capped
    when: {expr: "limit > 150000"}       # a Python boolean expression over columns
    modifies: [limit]
    then: [{step: cap_limit}]
```

`components.py`:

```python
from decikit.pipeline import param, step


def debt_ratio(income: float, debt: float) -> float:
    return debt / income


def eligible(debt_ratio: float, max_ratio: float = param(0.45)) -> bool:
    return debt_ratio <= max_ratio


@step(output="limit")
def no_offer(income: float) -> float:
    return 0.0


@step(output="limit")
def cap_limit(limit: float, cap: float = param(150000.0)) -> float:
    return min(limit, cap)
```

`limit_band.json`:

```json
{"type": "decision_table", "name": "limit_band",
 "columns": {"lo": "Float64", "hi": "Float64", "limit": "Float64"},
 "rows": [{"lo": null, "hi": 10000, "limit": 15000}, {"lo": 10000, "hi": 40000, "limit": 60000},
          {"lo": 40000, "hi": null, "limit": 200000}],
 "expression": {"type": "between", "variable": "income", "lower_bound_column": "lo", "upper_bound_column": "hi"},
 "outputs": ["limit"], "default": [0.0]}
```

```python
import json
from pathlib import Path
import polars as pl
from decikit.pipeline import load_flow

documents = {"limit_band": json.loads(Path("limit_band.json").read_text())}
pipeline = load_flow("flow.yaml", documents=documents)
df = pl.DataFrame({"income": [8000.0, 30000.0, 90000.0], "debt": [1000.0, 20000.0, 10000.0]})
print(pipeline.run(df)["limit"].to_list())
print(pipeline.compile("fused").fallbacks())
```

```text
[15000.0, 0.0, 150000.0]
{}
```

## How it works

1. `load_flow` builds the same `flow`, `branch` and `loop` objects you would write by hand, so the engine, compiler, serving and debugger see an ordinary step.
2. A `step:` name is a public function or `Step` in the components module (the `components:` key, imported as a module), or a document in `documents`, loaded by its `type`. A name in both places is an error.
3. A `when:` is a component name, a bool column an earlier step wrote, or `{expr: "..."}`. An `expr` compiles as a one-rule tree and is false wherever an input is null.
4. The second row is ineligible (debt ratio 0.67), so `no_offer` set the limit to 0. The third passed the table's 200000 and `capped` cut it to 150000.
5. `fallbacks()` is empty: everything compiled.

## Node kinds

Each entry in `steps:` has exactly one of these keys. Unknown keys are an error.

| Node | Keys | Python equivalent |
|---|---|---|
| `step: name` | `as` | the component or document |
| `flow: name` | `steps`, or none to load `flows/name.yaml` | `flow(...)` |
| `branch: name` | `when`, `modifies`, `then`, `else`, `null_handling` | `branch(...)` |
| `loop: name` | `while`, `carries`, `max`, `steps` | `loop(...)` |
| `dag`, `each`, `optimise` | as their constructors | `dag(...)`, `each(...)`, `optimise(...)` |

A `then:`, `else:` or `steps:` list with several nodes becomes an unnamed `flow`. A `flow:` with no `steps` loads a shared subflow from `flows/<name>.yaml` beside the root file.

## Serving a flow file

Set `DECIKIT_API__PIPELINE=flow.yaml` instead of an import path. The pipeline is rebuilt from the file for each staged config version, so a new `limit_band.json` takes effect with the version. YAML needs `pip install 'decikit[yaml]'`. See [projects and serving](projects-and-serving.md).

## Common mistakes

!!! warning "A component name wins over a column name"
    If a component is called `eligible` and an earlier step wrote an `eligible` column, `when: eligible` runs the component again. Give them different names. A bad file raises a `WiringError` naming the file and node position.

## Next

- [Projects and serving](projects-and-serving.md): the config store, `decikit build`, `decikit serve`.
- [Trees, tables and scorecards](trees-tables-scorecards.md): the documents a `step:` can name.
- [Expressions and flow files architecture](../../architecture/configurable-steps/expr-and-flowfile.md): how `load_flow` is built.
