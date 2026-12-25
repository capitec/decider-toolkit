---
icon: lucide/list-tree
---

# Trees, tables and scorecards

Credit and fraud policy often arrives as a document that a business user owns: a decision tree, a rate card, a points scorecard. `TreeConfig`, `DecisionTableConfig` and `ScorecardConfig` load that JSON document and run it as a step. They sit in a `flow` beside your Python functions, and their thresholds are params, so retuning one never recompiles anything.

## Example

Each document loads from a dict, a JSON string or a `.json` path. Save the JSON in each tab under the name its Python line loads. A misspelt key, a quoted number or `true` for a number is refused when the document loads, with a message naming the place.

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
5. A scored variable's bins are `lower < x <= upper`. A null or NaN scores the `missing` points if set, else the `default`; a value no bin holds scores the `default`. Set `"nan_handling": "error"` on the variable to raise on a NaN instead (it was formerly scored as the top open bin, so served scores for NaN inputs changed). A literal bound of `0` counts as missing: it is taken from the neighbouring bin, or is open at the ends. To keep a bound at zero, write it as a param with a default of `0`.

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

## Reading the path a record took

To report why a tree answered, read the answer from the tree instead of copying its thresholds into Python, where they drift when the tree is retuned.

| Field | Adds a column holding |
|---|---|
| `path_output` | the id of the leaf that answered, null when the default row answered |
| `trace_output` | the ids of every node walked, joined with `>`, such as `root>decline` |
| `path_columns` | whatever a function of your own returns for the route the record took |

`path_output` and `trace_output` are names you set on the document. `path_columns` is a function `fn(route, tree) -> dict`, set in Python (a document never holds it), whose keys become output columns. It runs once per route when the step is built, not per row. `route.visits` lists the nodes passed, each with `node_id` and `branch`, and `route.result_idx` is the output row it ends at, `-1` for the default row. In a `"mode": "all"` tree, `path_output` and `trace_output` give one column per rule, `<rule>.<name>`.

```python
import json
import polars as pl
from decikit.pipeline import TreeConfig

doc = json.load(open("risk_tree.json"))
df = pl.DataFrame({"debt_ratio": [0.62, 0.30]})

traced = TreeConfig.load({**doc, "path_output": "leaf", "trace_output": "trace"})
print(traced.run(df).drop("debt_ratio"))


def last_test(route, tree):
    visit = route.visits[-1]
    return {"tested": visit.node_id, "branch": visit.branch}


custom = TreeConfig.load(doc).model_copy(update={"path_columns": last_test})
print(custom.run(df).drop("debt_ratio"))
```

```text
shape: (2, 3)
┌──────────┬─────────┬──────────────┐
│ decision ┆ leaf    ┆ trace        │
│ ---      ┆ ---     ┆ ---          │
│ str      ┆ str     ┆ str          │
╞══════════╪═════════╪══════════════╡
│ decline  ┆ decline ┆ root>decline │
│ approve  ┆ approve ┆ root>approve │
└──────────┴─────────┴──────────────┘
shape: (2, 3)
┌──────────┬────────┬────────┐
│ decision ┆ tested ┆ branch │
│ ---      ┆ ---    ┆ ---    │
│ str      ┆ str    ┆ i64    │
╞══════════╪════════╪════════╡
│ decline  ┆ root   ┆ 0      │
│ approve  ┆ root   ┆ 1      │
└──────────┴────────┴────────┘
```

## Common mistakes

!!! warning "A null takes the otherwise branch"
    A null `debt_ratio` makes `debt_ratio > 0.5` unknown, so the tree takes its otherwise branch and approves. Put the safe answer on the `then` side, fill the input upstream with `missing_as`, or set `"null_handling": "error"` on the tree.

!!! warning "A regex or case-insensitive match runs in Python"
    Exact, prefix, suffix and substring string matches stay compiled. A regex, `"case_sensitive": false` or a trimmed match runs the whole tree in Python. Check `compile("fused").fallbacks()`.

## Next

- [Parameter tables](parameter-tables.md): rows that a Python step loops over.
- [Flow files](flow-files.md): name a document as a `step:` in a YAML pipeline.
- [Configurable steps architecture](../../architecture/configurable-steps/index.md), with pages on [trees](../../architecture/configurable-steps/trees.md), [tables](../../architecture/configurable-steps/tables.md) and [scorecards](../../architecture/configurable-steps/scorecards.md).
