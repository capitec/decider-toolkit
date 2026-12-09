---
icon: lucide/list-tree
---

# Trees, tables and scorecards

Credit and fraud policy often arrives as a document that a business user owns: a decision tree, a rate card, a points scorecard. `TreeConfig`, `DecisionTableConfig` and `ScorecardConfig` load that JSON document and run it as a step. They sit in a `flow` beside your Python functions, and their thresholds are params, so retuning one never recompiles anything.

## Example

Each document loads from a dict, a JSON string or a `.json` path. Save the JSON in each tab under the name its Python line loads.

=== "Tree"

    A tree routes a record down one path of tests and reads its answer from a leaf. `risk_tree.json`:

    ```json
    {"type": "tree", "name": "risk",
     "tree": {"type": "flat_rule",
      "rule": {"rule": {"type": "unary", "id": "root",
        "condition": {"op": ">", "feature": "debt_ratio", "threshold": {"param": "max_ratio", "default": 0.5}},
        "then": {"type": "leaf", "id": "decline", "result_idx": 0},
        "otherwise": {"type": "leaf", "id": "approve", "result_idx": 1}}},
      "output": {"data": [{"decision": "decline"}, {"decision": "approve"}],
                 "default": {"decision": "refer"}, "dtypes": [["decision", "String"]]}}}
    ```

    ```python
    import polars as pl
    from decikit.pipeline import TreeConfig
    print(TreeConfig.load("risk_tree.json").run(pl.DataFrame({"debt_ratio": [0.62, 0.30]}))["decision"].to_list())
    ```

    ```text
    ['decline', 'approve']
    ```

=== "Decision table"

    A table takes the first row the record matches. `limit_table.json`:

    ```json
    {"type": "decision_table", "name": "limit",
     "columns": {"lo": "Float64", "hi": "Float64", "limit": "Float64"},
     "rows": [{"lo": null, "hi": 10000, "limit": 15000}, {"lo": 10000, "hi": null, "limit": 60000}],
     "expression": {"type": "between", "variable": "income", "lower_bound_column": "lo", "upper_bound_column": "hi"},
     "outputs": ["limit"], "default": [0.0]}
    ```

    ```python
    import polars as pl
    from decikit.pipeline import DecisionTableConfig
    print(DecisionTableConfig.load("limit_table.json").run(pl.DataFrame({"income": [8000.0, 25000.0, None]}))["limit"].to_list())
    ```

    ```text
    [15000.0, 60000.0, 0.0]
    ```

=== "Scorecard"

    A scorecard bins each variable into points and sums them into `score`, with each variable's points as reason codes. `app_card.json`:

    ```json
    {"type": "scorecard", "name": "app",
     "variables": [
      {"type": "constant", "score": 600, "output_name": "base"},
      {"type": "scored", "variable_name": "age", "default": {"value": 0},
       "bins": [{"value": -20, "upper_bound": 25},
                {"value": 10, "lower_bound": 25, "upper_bound": 55},
                {"value": 25, "lower_bound": 55}]}]}
    ```

    ```python
    import polars as pl
    from decikit.pipeline import ScorecardConfig
    print(ScorecardConfig.load("app_card.json").run(pl.DataFrame({"age": [22.0, 40.0, None]}))["score"].to_list())
    ```

    ```text
    [580.0, 610.0, 600.0]
    ```

    A scorecard fitted in `decikit.analytics` becomes a pipeline step the same way, with `points.bind(scorecard=card)`. See [scorecards](../model-development/scorecards.md).

## How it works

1. The `type` tag chooses the class. `ConfigurableStep.load(...)` reads any of the three.
2. `name` is the step's name and the key of its params in the params document.
3. A tree's leaf `result_idx` picks a row of `output.data`. A branch with no leaf, or `-1`, picks `output.default`.
4. A table row is `[lo, hi)` by default. A null input matches no row, so it takes `default`.
5. A scored variable's bins are `lower < x <= upper`. A null, or a value no bin holds, scores the variable's `default`. A literal bound of `0` counts as missing, so it is taken from the neighbouring bin, or is open at the ends; to keep a bound at zero, set it through a param whose default is `0`.

## Which one to use

| The policy is | Use |
|---|---|
| nested tests, one path per record | `TreeConfig` |
| independent rules you report one by one (fraud) | `TreeConfig` with a `prioritized_flat_rule` and `"mode": "all"` |
| a grid of bands and keys, such as a rate card | `DecisionTableConfig` |
| points per band, added up | `ScorecardConfig` |

Numbers that a Python step loops over are a [parameter table](parameter-tables.md) instead.

## Thresholds as params

A value written `{"param": "max_ratio", "default": 0.5}` is a param of the step. The params document overrides it per call, and the compiled kernel is reused:

```python
import polars as pl
from decikit.pipeline import TreeConfig
from decikit.lab.testing import no_recompile

risk = TreeConfig.load("risk_tree.json")
exe = risk.compile("fused")
df = pl.DataFrame({"debt_ratio": [0.62, 0.30]})
print(exe.run(df)["decision"].to_list())
with no_recompile():
    print(exe.run(df, params={"risk": {"max_ratio": 0.7}})["decision"].to_list())
```

```text
['decline', 'approve']
['approve', 'approve']
```

Table rows can be a param too: write `"rows": {"table": "card"}` and pass the rows in the params document. A `String` output of such a table must be declared as an `Enum` with its categories.

## Common mistakes

!!! warning "A null takes the otherwise branch"
    A null `debt_ratio` makes `debt_ratio > 0.5` unknown, so the tree takes its otherwise branch and approves. Put the safe answer on the `then` side, fill the input upstream with `missing_as`, or set `"null_handling": "error"` on the tree.

!!! warning "A regex or case-insensitive match runs in Python"
    Exact, prefix, suffix and substring string matches stay compiled. A regex, `"case_sensitive": false` or a trimmed match runs the whole tree in Python. Check `compile("fused").fallbacks()`.

## Next

- [Parameter tables](parameter-tables.md): rows that a Python step loops over.
- [Flow files](flow-files.md): name a document as a `step:` in a YAML pipeline.
- [Configurable steps architecture](../../architecture/configurable-steps/index.md), with pages on [trees](../../architecture/configurable-steps/trees.md), [tables](../../architecture/configurable-steps/tables.md) and [scorecards](../../architecture/configurable-steps/scorecards.md).
