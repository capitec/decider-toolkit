---
icon: lucide/credit-card
---

# Scorecards

A scorecard turns WOE bins and logistic regression coefficients into points per bin, so a record's score is the sum of its points. You reach for it when you need an explainable score on a familiar scale, such as 660 at odds of 15 to 1, with 20 points to double the odds.

## Example

```python
import numpy as np
import polars as pl
from decikit.analytics import (QuantileBinning, apply_scorecard, credit_score, fit_bins,
                               points, probability_default, scorecard)

rng = np.random.default_rng(3)
n = 5000
util = rng.beta(2, 3, n).round(2)
arrears = rng.poisson(1.0, n)
bad = (rng.random(n) < 1 / (1 + np.exp(3 - 3 * util - 0.5 * arrears))).astype(int)
df = pl.DataFrame({"utilisation": util, "arrears_count": arrears, "bad": bad})

bins = fit_bins(df, target="bad", method=QuantileBinning(4))   # Bins of utilisation and arrears_count
coefficients = {"utilisation": -0.9, "arrears_count": -0.8}   # from a logistic regression on WOE
card = scorecard(bins, coefficients, intercept=-1.8)          # pdo=20, base_score=660, base_odds=15

print(apply_scorecard(df.head(3), card).select("utilisation", "arrears_count", "utilisation_points", "arrears_count_points", "score"))
print(points(card, {"utilisation": 0.30, "arrears_count": 2}))
s = credit_score(0.05)
print(s, probability_default(s))
```

```text
shape: (3, 5)
┌─────────────┬───────────────┬────────────────────┬──────────────────────┬────────────┐
│ utilisation ┆ arrears_count ┆ utilisation_points ┆ arrears_count_points ┆ score      │
│ ---         ┆ ---           ┆ ---                ┆ ---                  ┆ ---        │
│ f64         ┆ i64           ┆ f64                ┆ f64                  ┆ f64        │
╞═════════════╪═══════════════╪════════════════════╪══════════════════════╪════════════╡
│ 0.64        ┆ 2             ┆ 299.66016          ┆ 307.225146           ┆ 606.885306 │
│ 0.68        ┆ 1             ┆ 299.66016          ┆ 318.745473           ┆ 618.405632 │
│ 0.2         ┆ 2             ┆ 337.495383         ┆ 307.225146           ┆ 644.720529 │
└─────────────┴───────────────┴────────────────────┴──────────────────────┴────────────┘
630.4926802539803
667 0.0497057
```

## How it works

1. `scorecard(bins, coefficients, intercept)` returns a `Scorecard`: the same bins, each with a `points` value, plus the model they were scored from (`pdo`, `base_score`, `base_odds`, `intercept` and `coefficients`). The coefficients come from a logistic regression of the bad flag on the WOE columns, so they are negative.
2. `pdo`, `base_score` and `base_odds` set the scale. The defaults are 20, 660 and 15.
3. `apply_scorecard` adds a `{variable}_points` column per variable and the total `score`. Pass `only_total=True` for the score alone. A null or NaN scores the missing bin's points; pass `nan_handling="error"` (also on `points`, `PointsStep.from_bins` and `apply_bins.bind`) to raise on a NaN instead.
4. `points` scores one record (a dict) and returns the total.
5. `credit_score` converts a probability of default to a score, and `probability_default` goes back. They use the same scale arguments as `scorecard`, so pass the same ones to both.

## Save and load

A `Scorecard` saves as one file: every variable's bins with their points, the points of a value in no bin, and the model.

```python
from decikit.types.bins import Scorecard

card.save("scorecard.json")
same = Scorecard.load("scorecard.json")
```

## As a pipeline step

`points.bind` wraps a scorecard as a pipeline step. It reads the variable columns, writes the per-variable points and writes `score` (rename it with `output_name=`). The step serialises to a `{"type": "scorecard"}` document, and `ConfigurableStep.load` reads it back.

```python
from decikit.pipeline import ConfigurableStep, ScorecardConfig

step = points.bind(scorecard=card)
document = step.model_dump_json()               # a {"type": "scorecard", ...} document
loaded = ConfigurableStep.load(document)
print(type(loaded).__name__, loaded == step, ScorecardConfig.load(document) == step)
```

```text
PointsStep True True
```

`PointsStep.from_bins(card)` builds the same step. `apply_bins.bind(bins=bins, to="woe")` does the same job for WOE encoding: for every feature of `bins` it reads the column, such as `utilisation`, and writes `utilisation_woe`. See [Trees, tables and scorecards](../pipeline/trees-tables-scorecards.md) for writing the document by hand.

## Common mistakes

!!! warning "Integers for scale arguments"
    `pdo`, `base_score`, `base_odds` and `intercept` must be floats. `pdo=20` raises a dispatch error, so write `pdo=20.0`, or leave the defaults.

!!! warning "Loading a saved Scorecard as a step"
    `ScorecardConfig.load` cannot read the file from `Scorecard.save`. Build the step with `PointsStep.from_bins(Scorecard.load(path))` or `points.bind(scorecard=card)`.

## Next

- [Walkthrough: build a scorecard](walkthrough.md) fits the coefficients too.
- [Pipeline guides](../pipeline/index.md) for running the step in a flow.
- [Scorecard architecture](../../architecture/configurable-steps/scorecards.md) for the document format.
