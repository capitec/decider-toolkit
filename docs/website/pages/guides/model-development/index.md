---
icon: lucide/chart-line
---

# Model Development

The `decikit.analytics` module covers the half of credit modelling that happens in a notebook: profile the data, build a target, engineer and select features, bin them, score, and measure. Every function takes plain polars (or pandas) data and returns plain data, so you can use them one at a time.

```mermaid
flowchart TB
    subgraph prepare [" "]
        direction LR
        A[Profile] --> B[Target] --> C[Features] --> D[Bin]
    end
    subgraph model [" "]
        direction LR
        E[Select] --> F[Score] --> G[Measure] --> H[Hand to a pipeline]
    end
    prepare --> model
    style prepare fill:none,stroke:none
    style model fill:none,stroke:none
```

## Pages in this track

- [Profiling](profiling.md): summary statistics for numeric and categorical columns, with special values such as `-999`.
- [Target and features](target-and-features.md): the default label, plus window features and ratios.
- [Binning](binning.md): turn a feature into bins and weight of evidence.
- [Feature selection](feature-selection.md): score features and drop weak, unstable or redundant ones.
- [Scorecards](scorecards.md): turn bins and coefficients into points and a score.
- [Metrics](metrics.md): Gini, AUC, information value and stability (PSI).
- [Walkthrough](walkthrough.md): the whole track on one dataset, start to finish.

## Production

A scorecard you have built is a model file. To run it in production, bind it to a pipeline step and serve it. That half is in the [Pipeline guides](../pipeline/index.md). For every function and its parameters, see the [API reference](../../api-reference/analytics/index.md).
