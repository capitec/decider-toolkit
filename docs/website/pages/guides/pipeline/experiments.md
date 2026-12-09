---
icon: lucide/flask-conical
---

# Experiments

An experiment answers "what happens to the population if we change this": a tighter limit, a stressed income, the code on another branch. It runs the unchanged flow (the baseline) and each scenario over the same records, batch by batch, and measures them with metrics.

## Example

The flow lives in a module so it can also run headlessly:

```python
# credit_exp.py
import polars as pl
from decikit.pipeline import flow, param, step

def ratio(income: float, debt: float) -> float:
    return debt / income

@step(output="approved")
def approved(ratio: float, limit: float = param(0.4, ge=0.0, le=1.0)) -> bool:
    return ratio <= limit

pipeline = flow(ratio, approved, name="credit").emit("ratio", "approved")
frame = pl.DataFrame({"income": [1000.0, 500.0, 2000.0, 800.0],
                      "debt": [350.0, 150.0, 900.0, 100.0]})
```

```python
from credit_exp import pipeline, frame
from decikit.lab.experiments import Experiment
from decikit.lab.experiments.metrics import Divergence, ValueCounts
from decikit.lab.experiments.plots import Changes

result = (Experiment("limits", pipeline)
          .scenario("limit_0.3", params={"credit": {"approved": {"limit": 0.3}}})
          .scenario("no_debt", overrides={"debt": 0.0})
          .metric(Divergence(column="approved"), ValueCounts(column="approved"))
          .plot(Changes(metric="divergence"))
          .run(frame))

print(result.status)
for name, s in result.summaries["divergence"].items():
    print(name, s.changed, "of", s.compared)
```

```text
RunStatus.COMPLETED
baseline 0 of 4
limit_0.3 1 of 4
no_debt 1 of 4
```

In a notebook, `result.show()` draws the report. `result.save_html(path)` writes it as one page. Plots need altair: `pip install 'decikit[experiments]'`.

## How it works

1. `Experiment(name, pipeline)` builds a definition. The data comes last, in `run(frame)`.
2. A scenario is one controlled change: `params` merge over the baseline's params, and `overrides` replace input columns. The baseline always runs first as `baseline`.
3. A metric collects from each run and reduces to a typed summary in `result.summaries[metric][scenario]`. `Divergence` counts records whose column differs from the baseline. `ValueCounts`, `Describe`, `Histogram` and `BranchFlows` are also built in.
4. A plot draws one metric's summaries. `result.status` is `COMPLETED` only if every scenario finished; a failed scenario gives `PARTIAL`, a noisy baseline gives `NON_REPRODUCIBLE`, and a failed baseline gives `FAILED` with the other scenarios `skipped`.

## Scenario variations

| Argument | Effect |
|---|---|
| `overrides={"ratio": 0.2}, at="credit/ratio"` | replaces a value a step produced, right after that step |
| `row=2` | applies `overrides` to that one record only |
| `revision="v1"` | runs the scenario on that git revision, in a fresh process |

Overriding a produced value without `at` is caught before anything runs.

## Run it headlessly

The definition is data. Save it, then run the file from a script or a job:

```python
from decikit.lab.experiments import run

experiment.save("experiment.json")           # `experiment` is the builder above, before .run()
result = run("experiment.json", frame, out_dir="results")   # result.json plus Parquet per scenario
```

`run` imports the flow from `flow.entry` (`module:attr`), which `save` infers when the pipeline is a module-level variable. `Experiment.start(frame)` runs in a background thread and returns a handle with `status`, `progress`, `cancel()` and `result()`.

## Common mistakes

!!! warning "A random step makes the run non-reproducible"
    The runner reruns each baseline batch and compares. If they differ, the status is `NON_REPRODUCIBLE`. Remove the randomness or the wall-clock read (check DCD001).

!!! warning "Uncommitted or untracked files make the run not reproducible"
    The manifest records the git state before the run. With uncommitted or untracked files, including a new `experiment.json` and an earlier run's `out_dir`, `manifest.reproducible` is false and the report's overview lists the files. Commit your work and git-ignore the `out_dir` (`results/` in `.gitignore`), then run.

!!! warning "Scenario names must be unique"
    `baseline` is taken, and so is any name used twice. `run` raises one `ValueError` listing every problem before anything executes.

## Next

- [Tutorial: compare two policy versions](walkthroughs/compare-two-policy-versions.md) runs a revision scenario against real git history.
- [Comparing versions](diff-and-equivalence.md) for record-level and proof-level comparison.
- [Experiments internals](../../architecture/lab/experiments.md) for custom metrics and plots, callbacks, reports, background jobs and the manifest.
