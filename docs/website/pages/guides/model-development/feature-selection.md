---
icon: lucide/list-filter
---

# Feature selection

Feature selection ranks candidate features and drops the weak, unstable or redundant ones. You reach for it after [profiling](profiling.md) and before [binning](binning.md) the survivors.

## Example

The frame has two strong features, a noisy one, a near copy of `utilisation`, and an id column.

```python
import numpy as np
import polars as pl
from decikit.analytics import correlation_clusters, feature_scores, select_by_iv

rng = np.random.default_rng(1)
n = 4000
util = rng.beta(2, 3, n)
arrears = rng.poisson(1.0, n).astype(float)
bad = (rng.random(n) < 1 / (1 + np.exp(3 - 3 * util - 0.5 * arrears))).astype(int)
df = pl.DataFrame({
    "account_id": np.arange(n),
    "utilisation": util,
    "arrears_count": arrears,
    "balance_ratio": util + rng.normal(0, 0.05, n),  # near copy of utilisation
    "noise": rng.normal(size=n),
    "bad": bad,
})
features = ["utilisation", "arrears_count", "balance_ratio", "noise"]

scores = feature_scores(df.select(features), df["bad"])
print(scores.select("feature", "iv", "gini"))

kept = select_by_iv(df, df["bad"], min_iv=0.02, keep=["account_id", "bad"])
print(kept.columns)

iv = dict(zip(scores["feature"], scores["iv"]))
clusters = correlation_clusters(kept.select(features[:3]), min_correlation=0.7, scores=iv)
print(clusters)
final = kept.drop(clusters.filter(~pl.col("is_best"))["feature"].to_list())
print(final.columns)
```

```text
shape: (4, 3)
┌───────────────┬──────────┬──────────┐
│ feature       ┆ iv       ┆ gini     │
│ ---           ┆ ---      ┆ ---      │
│ str           ┆ f64      ┆ f64      │
╞═══════════════╪══════════╪══════════╡
│ utilisation   ┆ 0.324915 ┆ 0.320716 │
│ arrears_count ┆ 0.238796 ┆ 0.260855 │
│ balance_ratio ┆ 0.33421  ┆ 0.318921 │
│ noise         ┆ 0.012219 ┆ 0.015471 │
└───────────────┴──────────┴──────────┘
['account_id', 'utilisation', 'arrears_count', 'balance_ratio', 'bad']
shape: (2, 3)
┌───────────────┬─────────┬─────────┐
│ feature       ┆ cluster ┆ is_best │
│ ---           ┆ ---     ┆ ---     │
│ str           ┆ i64     ┆ bool    │
╞═══════════════╪═════════╪═════════╡
│ utilisation   ┆ 1       ┆ false   │
│ balance_ratio ┆ 1       ┆ true    │
└───────────────┴─────────┴─────────┘
['account_id', 'arrears_count', 'balance_ratio', 'bad']
```

## How it works

1. `feature_scores` returns IV and Gini per feature in one table. Use it to rank. Its `psi` and `missing_share` columns are there too (`psi` fills in when you pass `baseline` and `current`).
2. `select_by_iv` keeps features with IV at or above `min_iv`. `noise` drops out. It returns the frame, not a list of names.
3. `keep=` names columns that pass through untouched, such as ids and the target. They are never scored or dropped.
4. `correlation_clusters` groups features whose correlation is at least `min_correlation`. With `scores`, the highest score in each cluster gets `is_best=True`. Only clusters with two or more members are listed.
5. Dropping the rest of each cluster leaves one of the correlated pair.

## Other filters

`select_by_gini` works like `select_by_iv`, with `min_gini` (default 0.05). `select_by_psi` drops features that drifted between two frames.

```python
from decikit.analytics import select_by_psi

half = n // 2
stable = select_by_psi(df[:half], df[half:], max_psi=0.25, keep=["account_id"])
print(stable.columns)
```

```text
['account_id', 'utilisation', 'arrears_count', 'balance_ratio', 'noise', 'bad']
```

Nothing drifts between two random halves, so every column stays.

## Common mistakes

!!! warning "Scoring on all the data"
    Select on the training sample only. Selecting on data that includes the hold-out leaks into your validation.

!!! warning "Non-numeric columns in correlation_clusters"
    `correlation_clusters` takes numeric columns only. Select them first, as the example does.

## Next

- [Binning and weight of evidence](binning.md) for the features you keep.
- [Metrics](metrics.md) for IV, Gini and PSI on their own.
- [Walkthrough: build a scorecard](walkthrough.md) uses these steps end to end.
