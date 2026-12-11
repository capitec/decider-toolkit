---
icon: lucide/chart-line
---

# Model Development

Turn raw data into a scored model with plain functions from `decikit.analytics`. Pass them polars or pandas columns (and, for some functions, pyspark or native Python values) and they return numbers, tables or fitted bins; fit on development data once, then apply the result to any sample, from test to production.

<!-- ## Example -->

```python title="Example: bin a feature and measure it"
import polars as pl           
from decikit.analytics import apply_bins, fit_bins, gini, iv

df = pl.read_csv("loans.csv")  # columns: utilisation, default (0 or 1)

bins = fit_bins(df, target="default")                                       # (1)!
woe = apply_bins(df["utilisation"], bins)                                   # (2)!

print(iv(df["utilisation"], df["default"], bins["utilisation"]))            # (3)!
print(gini(df["default"], df["utilisation"]))
```

1. **Fit bins.** `fit_bins` cuts every feature into ranges chosen to separate the good outcomes from the bad ones, and returns `Bins`: `bins["utilisation"]` is one feature's.
2. **Apply them.** `apply_bins` replaces each value with the weight of evidence of its bin, a number that says how risky that range is.
3. **Measure.** `iv` gives the information value of the feature and `gini` shows how well it ranks defaults.


## The analytics toolbox

Every function takes a polars or pandas column or frame, and they all live in `decikit.analytics`:

| Stage | Functions |
|---|---|
| Profiling | `describe_numeric`, `describe_categorical` |
| Target and features | `target_default`, `roll_rate_table`, `ratio_pairs`, `window_features` |
| Binning | `fit_bins`, `apply_bins` |
| Feature selection | `select_by_iv`, `select_by_gini`, `select_by_psi`, `correlation_clusters` |
| Scoring | `scorecard`, `apply_scorecard`, `credit_score`, `probability_default` |
| Metrics | `gini`, `iv`, `iv_table`, `psi`, `roc_auc` |

## Next

Follow the [Model Development guide](../guides/model-development/index.md) for each stage in turn, or build a whole scorecard in the [walkthrough](../guides/model-development/walkthrough.md). Every function is documented in the [API reference](../api-reference/analytics/index.md). Once the model is built, run it as a decision in the [Production Pipeline](pipeline.md).
