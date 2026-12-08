---
icon: lucide/route
---

# Walkthrough: build a scorecard

This walkthrough builds a small application scorecard from nothing but a generated frame. You bin three features, WOE-encode them, fit a logistic regression, build the scorecard, check Gini on a hold-out and hand the result to a pipeline with a cutoff you can tune. It uses the pieces from [binning](binning.md), [feature selection](feature-selection.md) and [scorecards](scorecards.md).

## 1. Generate a portfolio

Three features drive the bad flag, and `income` has some missing values. The first 8,000 rows train the model and the rest are the hold-out.

```python
import numpy as np
import polars as pl
from decikit.analytics import QuantileBinning, apply_bins, apply_scorecard, fit_bins, gini, scorecard
from decikit.pipeline import flow, param
from decikit.pipeline.steps.scorecard import PointsStep

rng = np.random.default_rng(11)
n = 12000
util = rng.beta(2, 3, n).round(2)
arrears = rng.poisson(1.0, n)
income = rng.lognormal(9.5, 0.4, n).round(-2)
p = 1 / (1 + np.exp(3.2 - 3 * util - 0.5 * arrears + 0.8 * (np.log(income) - 9.5)))
data = pl.DataFrame({"utilisation": util, "arrears_count": arrears, "income": income,
                     "bad": (rng.random(n) < p).astype(int)})
data = data.with_columns(pl.when(pl.int_range(n) % 25 == 0).then(None).otherwise(pl.col("income")).alias("income"))
train, test = data[:8000], data[8000:]
features = ["utilisation", "arrears_count", "income"]
print("bad rate", round(train["bad"].mean(), 3))
```

```text
bad rate 0.219
```

## 2. Bin on the training sample

Fit on `train` only. Missing `income` gets its own bin automatically.

```python
bins = {c: fit_bins(train[c], train["bad"], QuantileBinning(5)) for c in features}
```

## 3. WOE-encode and fit the regression

The environment has no scikit-learn or statsmodels, so the regression is a few Newton steps in numpy. If you have either library, use it instead: the inputs are the same WOE matrix and the bad flag.

```python
def woe(df):
    return np.column_stack([apply_bins(df[c], bins[c]).to_numpy() for c in features])

X = np.column_stack([np.ones(train.height), woe(train)])
y = train["bad"].to_numpy().astype(float)

beta = np.zeros(X.shape[1])
for _ in range(25):
    mu = 1 / (1 + np.exp(-X @ beta))
    beta += np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(len(beta)), X.T @ (y - mu))
intercept, coefficients = float(beta[0]), dict(zip(features, map(float, beta[1:])))
print(round(intercept, 3), {k: round(v, 3) for k, v in coefficients.items()})
```

```text
-1.277 {'utilisation': -1.078, 'arrears_count': -1.094, 'income': -1.139}
```

The coefficients are negative because WOE is positive for safe bins and the target is the bad flag. They are also close to 1, which is what WOE inputs give you when the bins are sound.

## 4. Build the scorecard and score a frame

```python
card = scorecard(bins, coefficients, intercept)
scored = apply_scorecard(test, card)
print(scored.select("utilisation", "arrears_count", "income", "score").head(3))
```

```text
shape: (3, 4)
┌─────────────┬───────────────┬─────────┬────────────┐
│ utilisation ┆ arrears_count ┆ income  ┆ score      │
│ ---         ┆ ---           ┆ ---     ┆ ---        │
│ f64         ┆ i64           ┆ f64     ┆ f64        │
╞═════════════╪═══════════════╪═════════╪════════════╡
│ 0.56        ┆ 1             ┆ null    ┆ 616.697456 │
│ 0.23        ┆ 1             ┆ 15400.0 ┆ 639.914259 │
│ 0.05        ┆ 1             ┆ 5900.0  ┆ 628.210291 │
└─────────────┴───────────────┴─────────┴────────────┘
```

The record with missing income still scores, because the missing bin has points.

## 5. Check Gini on the hold-out

`gini` expects a higher prediction to mean riskier, and a higher score means safer, so negate it.

```python
print("train gini", round(gini(train["bad"], -apply_scorecard(train, card)["score"]), 3))
print("test gini ", round(gini(test["bad"], -scored["score"]), 3))
```

```text
train gini 0.432
test gini  0.437
```

The two are close, so the model is not overfitting. See [Metrics](metrics.md) for more checks.

## 6. Hand it to a pipeline

`PointsStep.from_bins(card)` makes the scorecard a step. Add a policy step with a `param` cutoff, and the result is a flow you can run on a record and tune without code changes.

```python
def decision(score: float, cutoff: float = param(630.0)) -> bool:
    return score >= cutoff

policy = flow(PointsStep.from_bins(card), decision, name="policy")
record = {"utilisation": 0.30, "arrears_count": 1, "income": 18000.0}
out = policy.run(record)
print(round(out["score"], 1), out["decision"])
print(policy.run(record, params={"policy": {"decision": {"cutoff": 700.0}}})["decision"])
```

```text
639.9 True
False
```

The second run raises the cutoff through the params document and the same record is now declined.

## Next

- [Scorecards](scorecards.md) for saving the scorecard and loading it as a configurable step.
- [Pipeline guides](../pipeline/index.md) for params, serving and testing the flow.
- [Scorecard architecture](../../architecture/configurable-steps/scorecards.md) for the document format.
