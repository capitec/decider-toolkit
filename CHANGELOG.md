# Changelog

## Unreleased

### Changed

- **The bins and scorecard steps moved next to the functions that bind them.** `decikit.pipeline.steps.scorecard` is
  removed, with no compatibility shim. Import from the analytics namespaces instead:

  | Was `from decikit.pipeline.steps.scorecard import ...` | Now |
  |---|---|
  | `BinsStep` | `from decikit.analytics.binning import BinsStep` |
  | `PointsStep`, `ScorecardConfig` | `from decikit.analytics.scoring import PointsStep, ScorecardConfig` |
  | `ScoredVariable`, `BoundBin`, `ValuesBin`, `DefaultBin` | `from decikit.analytics.binning.schema import ...` (also re-exported by `decikit.analytics.scoring.schema`) |
  | `AdjustedVariable`, `ConstantScore` | `from decikit.analytics.scoring.schema import ...` |
  | `points_of` | private now; use `points(scorecard, record)` or `ScoredVariable.value_of(x)` |

  `from decikit.pipeline import ScorecardConfig` keeps working.
- **`apply_bins` maps a whole table through a `Bins`, not one feature through one `FeatureBins`.** It takes a record
  (`{"age": 31}` gives `{"age": ...}`), a Polars LazyFrame or DataFrame, a pandas DataFrame, or one named Series, and
  looks each column up in `bins` by name. The `pl.Expr` form is removed: use `apply_bins(df.select(list(bins)), bins)`
  on a frame instead of `df.with_columns(apply_bins(pl.col("x"), bins))`. A single `FeatureBins` is wrapped with
  `Bins.of(bins)`, or `Bins.of(age=bins)` when it has no `feature`.
- **`BinsStep` maps every feature of its `Bins`,** writing `{feature}_woe` (or `{feature}_index`) for each one.
  - `apply_bins.bind(bins=..., to=...)` and `BinsStep.from_bins(bins, to, name, nan_handling)` lose their `feature=`
    argument.
  - The step holds `variables` (a list) instead of `variable`.
  - `outputs` (a tuple of column names) replaces `output`.
  - The default step name is `bins_woe` or `bins_index`.

  A v0.1.1 `"bins"` document with a single `variable` still loads, as a step of one variable.
- **Saved documents load unchanged.** The `"bins"`, `"scorecard"`, `"scored"`, `"adjusted"` and `"constant"` type tags
  are the same, so JSON written by v0.1.1 loads and scores as before.
- **Kernels recompile once after upgrading.** The compiled-kernel cache is keyed by module path, so the first run of a
  bins or scorecard step on each machine compiles again.
- `decikit.lab` structural diffs between a revision from before this change and one from after may report the
  scorecard and bins nodes as changed, because their class moved module.

### Added

- `Bindable` is exported from `decikit.pipeline.steps`, the base class of a step that a `decikit_function` binds to.
- `ScoredVariable.value_of(x)` scores one value as the variable's pipeline node would, with every param at its default.
