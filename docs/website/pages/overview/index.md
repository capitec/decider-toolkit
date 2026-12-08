---
icon: lucide/blocks
---

# Overview

Two halves, one package: build the model, then run it as a decision.

<div class="duo" markdown="1">

<div class="duo-card duo-dev" markdown="1">

**Model Development**

Profile, bin, select and score features on polars or pandas.

```python
from decikit.analytics import apply_bins, fit_bins, gini
```

[↗](model-development.md "Explore Model Development")

</div>

<div class="duo-bend duo-bend-a"></div>

<div class="duo-bend duo-bend-b"></div>

<div class="duo-card duo-prod" markdown="1">

**Production Pipeline**

Turn plain functions into a pipeline for a table or one record.

```python
from decikit.pipeline import flow, param
```

[↗](pipeline.md "Explore Production Pipeline")

</div>

</div>
