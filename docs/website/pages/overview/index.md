---
icon: lucide/blocks
---

# Overview

Two halves, one package: build the model, then run it as a decision.

<div class="duo" markdown="1">

<div class="duo-card duo-dev" markdown="1">

**Model Development**

Profile features, bin them, select the strongest, then score and measure the result, on polars or pandas.

```python
from decikit.analytics import apply_bins, fit_bins, gini
```

[Explore →](model-development.md)

</div>

<div class="duo-bend duo-bend-a"></div>

<div class="duo-bend duo-bend-b"></div>

<div class="duo-card duo-prod" markdown="1">

**Production Pipeline**

Turn plain Python functions into a pipeline that runs over a whole table or one record, and serve it over HTTP.

```python
from decikit.pipeline import flow, param
```

[Explore →](pipeline.md)

</div>

</div>
