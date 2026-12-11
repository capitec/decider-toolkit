---
icon: lucide/chart-column
---

# Binning and weight of evidence

Binning cuts a numeric feature into ranges. Weight of evidence (WOE) replaces each range with a number that says how much safer or riskier it is than average. You reach for it before fitting a scorecard, or whenever you need a stable, explainable version of a raw feature.

## Example

```python
import numpy as np
import polars as pl
from decikit.analytics import QuantileBinning, apply_bins, fit_bins, iv_table

rng = np.random.default_rng(7)
n = 5000
util = rng.beta(2, 3, n).round(2)
bad = (rng.random(n) < 1 / (1 + np.exp(3 - 3.5 * util))).astype(int)
df = pl.DataFrame({"utilisation": util, "bad": bad}).with_columns(
    pl.when(pl.int_range(n) % 20 == 0).then(None)         # missing
    .when(pl.int_range(n) % 33 == 1).then(-1.0)           # special value
    .otherwise(pl.col("utilisation")).alias("utilisation")
)

bins = fit_bins(df, target="bad", method=QuantileBinning(4), special_values=[-1.0])
print(iv_table(df["utilisation"], df["bad"], bins["utilisation"]).select("bin", "count", "bad_rate", "woe", "iv"))
print(apply_bins(df["utilisation"], bins).head(4).to_list())
```

```text
shape: (6, 5)
┌──────────────┬───────┬──────────┬───────────┬──────────┐
│ bin          ┆ count ┆ bad_rate ┆ woe       ┆ iv       │
│ ---          ┆ ---   ┆ ---      ┆ ---       ┆ ---      │
│ enum         ┆ i64   ┆ f64      ┆ f64       ┆ f64      │
╞══════════════╪═══════╪══════════╪═══════════╪══════════╡
│ (-inf, 0.24] ┆ 1159  ┆ 0.081104 ┆ 0.970392  ┆ 0.158831 │
│ (0.24, 0.39] ┆ 1182  ┆ 0.119289 ┆ 0.54391   ┆ 0.058838 │
│ (0.39, 0.55] ┆ 1186  ┆ 0.193086 ┆ -0.023785 ┆ 0.000128 │
│ (0.55, inf]  ┆ 1079  ┆ 0.367006 ┆ -0.907657 ┆ 0.226154 │
│ -1           ┆ 144   ┆ 0.194444 ┆ -0.04422  ┆ 0.00004  │
│ missing      ┆ 250   ┆ 0.24     ┆ -0.305199 ┆ 0.005005 │
└──────────────┴───────┴──────────┴───────────┴──────────┘
[-0.3051986347048023, -0.04422027850361192, 0.9703921528042125, -0.023784772680561127]
```

## How it works

1. `fit_bins(df, target="bad", method=...)` learns the cuts of every column except the target (and `weight`), and, because a target is given, the WOE of each bin. The columns are fitted in parallel, one thread per CPU core; `parallel=False` fits them one by one. It returns `Bins`, the bins of every feature by name, and `bins["utilisation"]` is the `FeatureBins` of one feature. A single Series works too: `fit_bins(df["utilisation"], df["bad"])` returns a `Bins` holding just `utilisation`.
2. `QuantileBinning(4)` makes four bins with about the same number of rows each.
3. Missing values (null or NaN) always get their own `missing` bin; `apply_bins(..., nan_handling="error")` raises on a NaN instead. Each entry in `special_values` also gets its own bin, so a sentinel like `-1` is never mixed into a real range.
4. `iv_table` shows count, bad rate, WOE and IV per bin. Positive WOE means fewer bads than average.
5. `apply_bins` swaps each value for its bin's WOE, finding the bins by the column's name. It takes a series, a whole frame (every column must have bins; select the binned ones with `df.select(list(bins))`) or a record dict. Use `to="bin"` for the label or `to="index"` for the position.

## Choose your own cuts

Use `ManualBinning` when policy or domain knowledge sets the boundaries.

```python
from decikit.analytics import ManualBinning

manual = fit_bins(df["utilisation"], df["bad"], ManualBinning([0.3, 0.6]))
print([b.label for b in manual["utilisation"].bins])
```

```text
['(-inf, 0.3]', '(0.3, 0.6]', '(0.6, inf]', 'missing']
```

`OptimalBinning` searches for the bins that maximise IV under the constraints you set. With its defaults it imposes no shape, so on noisy data the bad rate can go up and down from bin to bin; pass `monotonic_trend="ascending"` or `"descending"` for bins whose bad rate moves one way, as a scorecard needs. It needs the extra: `pip install "decikit[binning]"`.

## Save and load

`Bins` saves every feature's bins as one JSON or YAML file, so the exact cuts used in training ship with the model. It reads as a dict of `FeatureBins` by feature, so every function that takes a dict of bins takes it too.

```python
from decikit.types.bins import Bins

bins.save("bins.json")
print(list(Bins.load("bins.json")), Bins.load("bins.json") == bins)
```

```text
['utilisation'] True
```

## Common mistakes

!!! warning "Fitting on the wrong rows"
    Fit bins on the training sample only. Apply the same `Bins` to hold-out and live data.

!!! warning "No target, no WOE"
    Without a target, `fit_bins` returns the cuts only, and `apply_bins(..., to="woe")` has nothing to return.

## Next

- [Feature selection](feature-selection.md) ranks features by the IV that binning produces.
- [Scorecards](scorecards.md) turn bins and coefficients into points.
- [Scorecard architecture](../../architecture/configurable-steps/scorecards.md) covers the document format.
