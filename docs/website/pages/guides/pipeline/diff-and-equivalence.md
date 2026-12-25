---
icon: lucide/git-compare
---

# Comparing versions

Before a new version of a policy ships, you want to know what changed in the code, which decisions change because of it, and whether a refactor is only a refactor. `decikit.lab.diff` answers each question without comparison code of your own.

## Example

Two versions of a small credit flow. The new one adds a 50 fee to the debt and raises the default limit.

```python
import polars as pl
from decikit.pipeline import flow, param, step
from decikit.lab import diff

@step(id="0a0a0a0a0a01")
def ratio(income: float, debt: float) -> float:
    return debt / income

@step(id="0a0a0a0a0a02")
def approved(ratio: float, limit: float = param(0.4, ge=0.0, le=1.0)) -> bool:
    return ratio <= limit

@step(output="ratio", name="ratio", id="0a0a0a0a0a01")
def ratio_with_fee(income: float, debt: float) -> float:
    return (debt + 50.0) / income

@step(output="approved", name="approved", id="0a0a0a0a0a02")
def approved_v2(ratio: float, limit: float = param(0.45, ge=0.0, le=1.0)) -> bool:
    return ratio <= limit

old = flow(ratio, approved, name="credit", id="0a0a0a0a0a00")
new = flow(ratio_with_fee, approved_v2, name="credit", id="0a0a0a0a0a00")

s = diff.structure(old, new)
print("identical:", s.identical)
for c in s.changed_steps:
    print("changed", c.ref.path, "code" if c.code else "", "params" if c.params else "")
for p in s.params:
    print("param", p.name, p.field, p.old, "->", p.new)

frame = pl.DataFrame({"application_id": ["a", "b", "c", "d"],
                      "income": [1000.0, 500.0, 2000.0, 800.0],
                      "debt": [350.0, 150.0, 900.0, 100.0]})
o = diff.outputs(old.emit("ratio"), new.emit("ratio"), frame, key="application_id")
print(o.rows_compared, o.rows_changed, list(o.columns))
print(o.table().select('application_id', 'old', 'new'))

print(diff.prove(old, old).tier, diff.prove(old, new).identical)
```

```text
identical: False
changed credit/ratio code 
changed credit/approved  params
param limit default 0.4 -> 0.45
4 4 ['ratio']
shape: (4, 3)
┌────────────────┬───────┬────────┐
│ application_id ┆ old   ┆ new    │
│ ---            ┆ ---   ┆ ---    │
│ str            ┆ str   ┆ str    │
╞════════════════╪═══════╪════════╡
│ a              ┆ 0.35  ┆ 0.4    │
│ b              ┆ 0.3   ┆ 0.4    │
│ c              ┆ 0.45  ┆ 0.475  │
│ d              ┆ 0.125 ┆ 0.1875 │
└────────────────┴───────┴────────┘
ir_hash None
```

## How it works

1. `diff.structure(old, new)` compares the two pipelines without running them. It reports changed steps (`code`, `consts`, `inputs`, `outputs`, `params`), added, removed and renamed steps, and param changes.
2. Steps match by durable id first, then by path. Commit ids with `decikit ids` so a rename shows as a rename, not a removal plus an addition.
3. `diff.outputs(old, new, frame, key=...)` runs both versions over one frame and counts the rows and columns that differ. `key` labels the rows. Only emitted values are compared, so emit what you care about (`old.emit("ratio")`).
4. `approved` is missing from `o.columns` because no decision flipped on these four records. Only columns with a changed row are listed.
5. `diff.prove(old, new)` returns `identical=True` only when it can prove both versions compute the same outputs for every input. Otherwise it returns `None`, never `False`. Here the changed code and params mean it cannot prove anything.

## Between git revisions

Usually the old version is a commit. `diff.revisions` checks each revision out into a temporary git worktree and loads the pipeline in a fresh process, so the two never share imported modules.

```python
r = diff.revisions("v1", "HEAD", entry="lending.pipeline:build")
r.structure()
r.outputs(frame, key="application_id")
```

From the command line, the exit status is 1 when something differs:

```bash
decikit diff v1 HEAD lending.pipeline:build --data applications.parquet --key application_id
```

`--data` is a data file path (see [Data](data-and-datasets.md)). Run it from the repository root.

## Proving a refactor

`prove` has two tiers that can say yes: equal IR hashes (for example a rename with durable ids), and, with `pip install 'decikit[prove]'`, a z3 check of changed trees and decision tables. Arbitrary Python is never proven, so rewriting `x * 2` as `x + x` comes back as `identical=None`. For those cases compare outputs over a population that covers your edge cases.

## Common mistakes

!!! warning "A tree with a regex, case-insensitive or trimmed match always looks changed"
    Such a tree runs a Python row function that can't be hashed by its content, so `structure` reports its `code` as changed even against itself, and `prove` returns `identical=None`. Compare its outputs with `--data` or `diff.outputs`.

!!! warning "Some trees and tables can't be proven"
    The z3 check does not model params (a `{"param": ...}` value, or table rows from params), `trace_output`, `path_columns`, `"null_handling": "error"`, computed features other than `+`, `-`, `*`, `abs` and comparisons, or regex, case-insensitive and trimmed string matches. A changed tree or table that uses one comes back from `prove` as `identical=None`, and `reason` names what stopped it. Compare outputs over a population with `--data` or `diff.outputs` instead.

!!! warning "Both versions must return the same number of rows"
    `diff.outputs` aligns rows by position. A frame step that filters rows differently in each version raises a `ValueError`.

## Next

- [Tutorial: compare two policy versions](walkthroughs/compare-two-policy-versions.md) runs all four calls on one project.
- [Experiments](experiments.md) compare whole scenarios over a population.
- [Lab: diff](../../architecture/lab/diff.md) covers hashing, tiers and the z3 encoding.
