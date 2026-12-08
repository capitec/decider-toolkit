---
icon: lucide/target
---

# Target and features

Before you can fit anything you need a label (did the account default?) and features (what did it look like beforehand?). Both are built from the same table of dated records per account.

## Example

```python
import numpy as np
import polars as pl
from datetime import date
from decikit.analytics import Ratio, WindowFeature, target_default, window_features

rng = np.random.default_rng(1)
tx = pl.DataFrame({
    "account": np.repeat(["a", "b", "c", "d"], 8),
    "date": [date(2024, m, 1) for m in range(1, 9)] * 4,
    "spend": rng.uniform(100, 400, 32).round(),
    "default": [0] * 8 + [0] * 4 + [1] * 4 + [0] * 8 + [0] * 6 + [1] * 2,
})

# Half 1: the label. Does the account default in the next 3 months?
labelled = tx.with_columns(
    target_default(pl.col("default"), pl.col("account"), pl.col("date"), "3mo")
)
print(labelled.filter(pl.col("account") == "b").drop("spend"))

# Half 2: features. Spend now against the 3-month average.
spend_trend = Ratio(WindowFeature("spend", "last", "1mo"), WindowFeature("spend", "mean", "3mo"))
features = window_features(labelled, [WindowFeature("spend", "max", "3mo"), spend_trend],
                           observation_date="date", account="account")
print(features.filter(pl.col("account") == "a").drop("default"))
```

```text
shape: (8, 4)
┌─────────┬────────────┬─────────┬────────────────┐
│ account ┆ date       ┆ default ┆ target_default │
│ ---     ┆ ---        ┆ ---     ┆ ---            │
│ str     ┆ date       ┆ i64     ┆ i8             │
╞═════════╪════════════╪═════════╪════════════════╡
│ b       ┆ 2024-01-01 ┆ 0       ┆ 0              │
│ b       ┆ 2024-02-01 ┆ 0       ┆ 1              │
│ b       ┆ 2024-03-01 ┆ 0       ┆ 1              │
│ b       ┆ 2024-04-01 ┆ 0       ┆ 1              │
│ b       ┆ 2024-05-01 ┆ 1       ┆ null           │
│ b       ┆ 2024-06-01 ┆ 1       ┆ null           │
│ b       ┆ 2024-07-01 ┆ 1       ┆ null           │
│ b       ┆ 2024-08-01 ┆ 1       ┆ null           │
└─────────┴────────────┴─────────┴────────────────┘
shape: (8, 6)
┌─────────┬────────────┬───────┬────────────────┬───────────────┬─────────────────────────────────┐
│ account ┆ date       ┆ spend ┆ target_default ┆ spend_max_3mo ┆ spend_last_1mo__per__spend_mea… │
│ ---     ┆ ---        ┆ ---   ┆ ---            ┆ ---           ┆ ---                             │
│ str     ┆ date       ┆ f64   ┆ i8             ┆ f64           ┆ f64                             │
╞═════════╪════════════╪═══════╪════════════════╪═══════════════╪═════════════════════════════════╡
│ a       ┆ 2024-01-01 ┆ 254.0 ┆ 0              ┆ null          ┆ null                            │
│ a       ┆ 2024-02-01 ┆ 385.0 ┆ 0              ┆ null          ┆ null                            │
│ a       ┆ 2024-03-01 ┆ 143.0 ┆ 0              ┆ null          ┆ null                            │
│ a       ┆ 2024-04-01 ┆ 385.0 ┆ 0              ┆ 385.0         ┆ 1.26506                         │
│ a       ┆ 2024-05-01 ┆ 194.0 ┆ 0              ┆ 385.0         ┆ 0.806094                        │
│ a       ┆ 2024-06-01 ┆ 227.0 ┆ null           ┆ 385.0         ┆ 0.844913                        │
│ a       ┆ 2024-07-01 ┆ 348.0 ┆ null           ┆ 348.0         ┆ 1.357607                        │
│ a       ┆ 2024-08-01 ┆ 223.0 ┆ null           ┆ 348.0         ┆ 0.838346                        │
└─────────┴────────────┴───────┴────────────────┴───────────────┴─────────────────────────────────┘
```

## How it works

1. `target_default` looks forward from each row. With `"3mo"`, account `b` on 1 February gets a 1 because it defaults inside February to April (window `(t, t + 3mo]`). On 1 January the window holds no default, so the label is 0.
2. The label is `null` where it cannot be known: the account is already in default (`b` from May), or the window runs past the last observation (`a` from June). Filter those rows out before you fit: `labelled.filter(pl.col("target_default").is_not_null())`.
3. `window_features` looks backward. `WindowFeature("spend", "max", "3mo")` is the highest spend in the window `(t - 3mo, t]`, per account.
4. A feature is `null` until the account has a full window of history, which is why the first three rows of `a` are empty.
5. `Ratio` divides one window feature by another. Here it compares this month's spend with the 3-month average. The output column is named `{numerator}__per__{denominator}`, and a zero denominator gives `null`.

## Variations

`definition="point_in_time"` asks a different question: is the account in default exactly at `t + N`, not at any point before it? The default `"ever"` suits most models.

```python
target_default(pl.col("default"), pl.col("account"), pl.col("date"), "12mo", definition="point_in_time")
```

`ratio_pairs` builds many ratios at once for exploration. It forms every ordered pair of the column, operation and window combinations, so the list grows fast: 3 columns, 2 operations and 3 windows give 18 aggregates and 306 ratios.

```python
from decikit.analytics import ratio_pairs

ratios = ratio_pairs(["balance", "spend"], operations=("mean",), windows=("1mo", "3mo"))
len(ratios)  # 12
```

Pass the list straight to `window_features`, then let [feature selection](feature-selection.md) drop the weak ones. Supported operations are `sum`, `mean`, `max`, `min`, `first` and `last`.

## Understanding the portfolio

These helpers show how defaults behave before you pick a window. They return plain tables.

- `maturity_table(default_flag, account, observation_date)` gives the default rate by months on book, so you can see when defaults level off and how long the performance window should be. `cohort` assigns each account to its opening period for grouping.
- `transition_matrix(arrears, account, observation_date, bands, performance_window)` counts how accounts move between arrears bands. The arrears are in days and `bands` are cut points, for example `[0, 30, 60, 90]`. `roll_rate_table` turns the counts into roll-forward, roll-back and milling rates and flags the point of no return.

## Common mistakes

!!! warning "Training on null labels"
    Rows with a `null` target are not "good". Keep them in and a model learns from accounts whose outcome is unknown.

!!! warning "Windows are calendar months"
    `"3mo"` counts calendar months of observations, so use month-end or month-start snapshots. Data with several rows per month collapses to the last row of each month for the label.

## Next

- [Binning](binning.md) turns these features into bins.
- [Metrics](metrics.md) measures how well a feature separates the label.
- [API reference](../../api-reference/analytics/featurisation.md) for every argument.
