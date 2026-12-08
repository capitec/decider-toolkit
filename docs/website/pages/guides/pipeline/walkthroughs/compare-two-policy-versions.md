---
icon: lucide/scale
---

# Tutorial: compare two policy versions

A credit team wants to loosen its affordability rule and change how the credit limit is computed. Before the change ships they need to know what changed, which applicants get a different decision, and whether a clean-up of the risk-band table changed anything.

You will build a small lending project in git, change it, then compare the versions with `decikit diff`, a z3 proof and an experiment. Install the extras first: `pip install 'decikit[prove,experiments]'`.

## 1. Create the project and data

The project is a package, `lending/`, with the pipeline below, a params document in `lending/configs/1.0.0/params.json`, and 2,000 synthetic applications in `datasets/applications.parquet`. Commit it and tag the commit `v1`.

```python
from decikit.pipeline import DecisionTableConfig, flow, param, step
from decikit.types import Text


@step
def disposable_income(net_income: float, expenses: float) -> float:
    return net_income - expenses


@step
def instalment_ratio(instalment: float, disposable_income: float) -> float:
    return instalment / disposable_income if disposable_income > 0 else 9.99


risk_band = DecisionTableConfig.load({
    "type": "decision_table", "name": "risk_band",
    "columns": {"lo": "Float64", "hi": "Float64", "band": "String"},
    "rows": [{"lo": None, "hi": 600.0, "band": "C"},
             {"lo": 600.0, "hi": 700.0, "band": "B"},
             {"lo": 700.0, "hi": None, "band": "A"}],
    "expression": {"type": "between", "variable": "bureau_score",
                   "lower_bound_column": "lo", "upper_bound_column": "hi"},
    "outputs": ["band"], "default": ["C"]})


@step
def approved(instalment_ratio: float, band: Text, max_ratio: float = param(0.35, ge=0.0, le=1.0)) -> bool:
    return band != "C" and instalment_ratio <= max_ratio


@step
def credit_limit(approved: bool, disposable_income: float, multiple: float = param(3.0, ge=0.0)) -> float:
    return disposable_income * multiple if approved else 0.0


def build():
    return flow(disposable_income, instalment_ratio, risk_band, approved, credit_limit,
                name="lending").emit("band", "approved")
```

Run it over the data to see today's policy:

```python
import polars as pl
from lending.pipeline import build

apps = pl.read_parquet("datasets/applications.parquet")
out = build().compile("fused").run(apps)
print(out.group_by("band").agg(pl.len(), pl.col("approved").sum().alias("approved")).sort("band"))
```

```text
shape: (3, 3)
┌──────┬─────┬──────────┐
│ band ┆ len ┆ approved │
│ ---  ┆ --- ┆ ---      │
│ str  ┆ u32 ┆ u32      │
╞══════╪═════╪══════════╡
│ A    ┆ 622 ┆ 260      │
│ B    ┆ 557 ┆ 238      │
│ C    ┆ 821 ┆ 0        │
└──────┴─────┴──────────┘
```

## 2. Change a param and a step

The new policy loosens `max_ratio` from 0.35 to 0.40, and the limit now nets off the new instalment. Edit the file, commit and tag `v2`.

```diff
-def approved(instalment_ratio: float, band: Text, max_ratio: float = param(0.35, ge=0.0, le=1.0)) -> bool:
+def approved(instalment_ratio: float, band: Text, max_ratio: float = param(0.40, ge=0.0, le=1.0)) -> bool:
-def credit_limit(approved: bool, disposable_income: float, multiple: float = param(3.0, ge=0.0)) -> float:
-    return disposable_income * multiple if approved else 0.0
+def credit_limit(approved: bool, disposable_income: float, instalment: float, multiple: float = param(3.0, ge=0.0)) -> float:
+    return (disposable_income - instalment) * multiple if approved else 0.0
```

## 3. Diff and prove

`decikit diff` checks each revision out into a temporary worktree, so the two versions never share modules. With `--data` it also runs both over the applications.

```text
$ decikit diff v1 v2 lending.pipeline:build --data datasets/applications.parquet --key application_id
structure: differs
  changed lending/approved: params
  changed lending/credit_limit: code, inputs
  param lending/approved.max_ratio default: 0.35 -> 0.4
outputs: 567 of 2000 rows changed
  credit_limit: 567 changed, max abs 31154.339999999997
  approved: 69 changed
$ echo $?
1
```

69 applicants move from declined to approved, and every approved limit drops, because it now nets off the instalment. The exit status is 1 when anything differs, so a CI job can fail on an unexpected change.

Now a refactor that should change nothing: split band B at 650. `diff.prove` asks z3 whether any input gets a different band. The first attempt has a slip, the upper edge of B moved to 690.

```python
import importlib
from pathlib import Path

import lending.pipeline
from decikit.lab import diff

old = lending.pipeline.build()
src = Path("lending/pipeline.py")
before = src.read_text()
ROW_B = '{"lo": 600.0, "hi": 700.0, "band": "B"},'
ROW_A = '{"lo": 700.0, "hi": None, "band": "A"}'

def attempt(row_b: str, row_a: str):
    src.write_text(before.replace(ROW_B, row_b).replace(ROW_A, row_a))
    importlib.reload(lending.pipeline)
    return diff.prove(old, lending.pipeline.build())

p = attempt('{"lo": 600.0, "hi": 690.0, "band": "B"},', '{"lo": 690.0, "hi": None, "band": "A"}')
print(p.tier, p.identical, p.evidence.counterexample)
p = attempt('{"lo": 600.0, "hi": 650.0, "band": "B"},\n             {"lo": 650.0, "hi": 700.0, "band": "B"},', ROW_A)
print(p.tier, p.identical, p.evidence.steps)
```

```text
smt None {'bureau_score': 696.0000000000002}
smt True ('lending/risk_band',)
```

z3 found a score of about 696 that was band B and is now band A. The intended split is proved identical for every float64 score, which test data can only sample.

!!! warning "Do not reorder the rows"
    In a `between` table an open bound (`None`) is filled from the neighbouring row, so putting the rows in A, B, C order changes the bands. `diff.prove` catches it.

## 4. Run an experiment and check it

An experiment compares the baseline (the code at HEAD, v2) with scenarios over the whole book: one runs the `v1` revision, one changes a param. The last lines cross-check the experiment against an independent revision diff.

```python
import polars as pl
from decikit.lab import diff
from decikit.lab.experiments import Experiment, ExperimentDef
from decikit.lab.experiments.metrics import Divergence, ValueCounts
from decikit.lab.experiments.plots import Changes

definition = ExperimentDef(
    name="policy_v2",
    flow={"entry": "lending.pipeline:build"},
    scenarios=[{"name": "v1", "revision": "v1"},
               {"name": "ratio_0.45", "params": {"lending": {"approved": {"max_ratio": 0.45}}}}],
    metrics=[Divergence(column="approved"), ValueCounts(column="approved")],
    plots=[Changes(metric="divergence")],
)
apps = pl.read_parquet("datasets/applications.parquet")
result = Experiment.from_def(definition).run(apps)

print(result.status)
for name, s in result.summaries["divergence"].items():
    print(name, s.changed, "of", s.compared)
for name, s in result.summaries["value_counts"].items():
    print(name, s.counts)
result.save_html("policy_v2.html")

# cross-check against an independent diff of the two revisions
o = diff.revisions("v1", "HEAD", entry="lending.pipeline:build").outputs(apps, key="application_id")
print("diff:", o.columns["approved"].changed)
assert o.columns["approved"].changed == result.summaries["divergence"]["v1"].changed
```

```text
RunStatus.COMPLETED
baseline 0 of 2000
v1 69 of 2000
ratio_0.45 56 of 2000
baseline {'False': 1433, 'True': 567}
v1 {'False': 1502, 'True': 498}
ratio_0.45 {'True': 623, 'False': 1377}
diff: 69
```

v2 approves 567 against v1's 498, and the same 69 decisions differ in both tools. Loosening the ratio to 0.45 would approve 56 more. `policy_v2.html` holds the metrics and chart for the review.

## Next

- [Comparing versions](../diff-and-equivalence.md): structure, outputs, revisions and proofs in depth.
- [Experiments](../experiments.md): scenarios, metrics, plots and headless runs.
- [Trees, tables and scorecards](../trees-tables-scorecards.md): the decision-table documents used here.
- [Projects and serving](../projects-and-serving.md): ship the winning version as a config version.
