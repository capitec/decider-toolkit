---
icon: lucide/gauge
---

# Metrics

Two questions decide whether a model is usable: does it rank risky accounts above safe ones (discrimination), and does the population still look like the one you built on (stability)? The metrics here answer both with one call each.

## Example

```python
import numpy as np
import polars as pl
from decikit.analytics import ManualBinning, fit_bins, gini, roc_auc, iv, psi, psi_table

rng = np.random.default_rng(42)

def make(n, shift=0.0):
    util = np.clip(rng.normal(0.5 + shift, 0.2, n), 0, 1)
    p = 1 / (1 + np.exp(-(4 * util - 2.5)))
    return pl.DataFrame({"utilisation": util, "default": (rng.random(n) < p).astype(int)})

train, oot = make(5000), make(2000, shift=0.1)
bins = fit_bins(train["utilisation"], train["default"], ManualBinning([0.3, 0.5, 0.7]))["utilisation"]

print("gini", round(gini(oot["default"], oot["utilisation"]), 3))
print("auc ", round(roc_auc(oot["default"], oot["utilisation"]), 3))
print("iv  ", round(iv(train["utilisation"], train["default"], bins), 3))
print("psi ", round(psi(train["utilisation"], oot["utilisation"], bins), 3))
print(psi_table(train["utilisation"], oot["utilisation"], bins).select(
    "bin", pl.col("baseline_share", "current_share", "psi").round(3)))

score = 700 - 100 * oot["utilisation"]          # a credit score: higher = safer
print("raw   ", round(gini(oot["default"], score), 3))
print("negated", round(gini(oot["default"], -score), 3))
```

```text
gini 0.393
auc  0.696
iv   0.501
psi  0.222
shape: (5, 4)
┌─────────────┬────────────────┬───────────────┬───────┐
│ bin         ┆ baseline_share ┆ current_share ┆ psi   │
│ ---         ┆ ---            ┆ ---           ┆ ---   │
│ enum        ┆ f64            ┆ f64           ┆ f64   │
╞═════════════╪════════════════╪═══════════════╪═══════╡
│ (-inf, 0.3] ┆ 0.164          ┆ 0.066         ┆ 0.089 │
│ (0.3, 0.5]  ┆ 0.338          ┆ 0.254         ┆ 0.023 │
│ (0.5, 0.7]  ┆ 0.349          ┆ 0.378         ┆ 0.002 │
│ (0.7, inf]  ┆ 0.149          ┆ 0.302         ┆ 0.107 │
│ missing     ┆ 0.0            ┆ 0.0           ┆ 0.0   │
└─────────────┴────────────────┴───────────────┴───────┘
raw    -0.393
negated 0.393
```

## How it works

1. `train` is the build sample and `oot` is a later, out-of-time sample whose utilisation has drifted up by 0.1. `fit_bins` cuts the build sample once, and every metric below reuses those `bins`.
2. `gini(target, prediction)` and `roc_auc(target, prediction)` measure ranking on the out-of-time data. They are linked: Gini is `2 * AUC - 1`. A Gini of 0.39 means a modest but real separation.
3. `iv(feature, target, bins)` is the information value of the feature: how much the bins separate goods from bads. Around 0.5 is strong. It is computed on the build sample, where the target is known and the bins were fitted. `iv_table` shows each bin's share of it, the way `psi_table` does for PSI below.
4. `psi(baseline, current, bins)` compares the share of accounts per bin between the two samples. `psi_table` shows where the shift comes from: here the lowest and highest bins carry almost all of the 0.22.
5. As a rule of thumb, PSI under 0.1 is stable, 0.1 to 0.25 is worth watching, and above 0.25 is a real shift. `select_by_psi` uses 0.25 as its default limit.

## Scores need negating

`gini` and `roc_auc` expect that a higher prediction means a higher risk of default. A credit score points the other way, so negate it. The last two lines of the example show the effect: the raw score gives `-0.393`, the negated score gives `0.393`.

## Common mistakes

!!! warning "A negative Gini"
    A Gini that is the mirror of what you expected (-0.39 instead of 0.39) means the prediction is oriented the wrong way. Negate it.

!!! warning "Measuring on the build sample only"
    Gini on the data you fitted on is optimistic. Report it on out-of-time data, as the example does, and compare it with the build value.

## Next

- [Feature selection](feature-selection.md) applies IV, Gini and PSI to many features at once.
- [Scorecards](scorecards.md) produces the score you measure here.
- [API reference](../../api-reference/analytics/metrics.md) for weights and the other arguments.
