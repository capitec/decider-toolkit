---
icon: lucide/scan-search
---

# Profiling

Profiling is the first look at a dataset. `describe_numeric` and `describe_categorical` return one row per column, so you can scan missing values, ranges and odd codes at a glance.

## Example

```python
import numpy as np
import polars as pl
from decikit.analytics import describe_numeric, describe_categorical

rng = np.random.default_rng(7)
n = 500
df = pl.DataFrame({
    "income": rng.normal(30000, 8000, n).round(),
    "utilisation": np.where(rng.random(n) < 0.05, -999, rng.uniform(0, 1, n).round(2)),
    "channel": rng.choice(["branch", "app", "web"], n),
}).with_columns(  # blank out every 20th income
    pl.when(pl.int_range(n) % 20 == 0).then(None).otherwise(pl.col("income")).alias("income")
)

numeric = describe_numeric(df, special_values=[-999])
print(numeric.select("feature", "count", "missing_share", "mean", "min", "max", "special_m999_count"))
print(describe_categorical(df).select("feature", "count", "top_1", "top_1_share", "min_level_share"))
```

```text
shape: (2, 7)
┌─────────────┬───────┬───────────────┬──────────────┬────────┬─────────┬────────────────────┐
│ feature     ┆ count ┆ missing_share ┆ mean         ┆ min    ┆ max     ┆ special_m999_count │
│ ---         ┆ ---   ┆ ---           ┆ ---          ┆ ---    ┆ ---     ┆ ---                │
│ str         ┆ i64   ┆ f64           ┆ f64          ┆ f64    ┆ f64     ┆ i64                │
╞═════════════╪═══════╪═══════════════╪══════════════╪════════╪═════════╪════════════════════╡
│ income      ┆ 475   ┆ 0.05          ┆ 28959.873684 ┆ 3988.0 ┆ 50295.0 ┆ 0                  │
│ utilisation ┆ 472   ┆ 0.0           ┆ 0.507987     ┆ 0.0    ┆ 1.0     ┆ 28                 │
└─────────────┴───────┴───────────────┴──────────────┴────────┴─────────┴────────────────────┘
shape: (1, 5)
┌─────────┬───────┬───────┬─────────────┬─────────────────┐
│ feature ┆ count ┆ top_1 ┆ top_1_share ┆ min_level_share │
│ ---     ┆ ---   ┆ ---   ┆ ---         ┆ ---             │
│ str     ┆ i64   ┆ str   ┆ f64         ┆ f64             │
╞═════════╪═══════╪═══════╪═════════════╪═════════════════╡
│ channel ┆ 500   ┆ app   ┆ 0.346       ┆ 0.322           │
└─────────┴───────┴───────┴─────────────┴─────────────────┘
```

## How it works

1. `describe_numeric` summarises every numeric column: counts, missing share, mean, quantiles, zero and negative counts and the most common value.
2. `special_values=[-999]` adds a `special_m999_count` column. The column name spells the value out: `-999` becomes `m999`, and `0.5` becomes `0_5`.
3. Special values are left out of the statistics. `utilisation` has 500 rows but a `count` of 472, a `min` of 0.0 and no `-999` in its mean, and the 28 coded rows show up in `special_m999_count`. Without `special_values`, the `-999` would drag the mean and `min` down. See [Binning](binning.md) for how they get their own bins.
4. `describe_categorical` does the same for text, categorical and boolean columns: the top three levels with their counts and shares, and the share of the rarest level.
5. The output is the same frame type as the input, so a pandas frame in gives a pandas frame out.

## Reading the output

Look for four things: a high `missing_share`, a `top_1_share` close to 1 (a column that barely varies), a `negative_count` on a column that should not go below zero, and a large `special_*_count`. A `n_unique` of 1 means the column carries no information.

## Next

- [Target and features](target-and-features.md) builds the label and the first features.
- [Binning](binning.md) shows how special values and missing values get their own bins.
- [API reference](../../api-reference/analytics/profiling.md) lists every column `describe_numeric` returns.
