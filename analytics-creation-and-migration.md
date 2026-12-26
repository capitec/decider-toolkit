# Analytics creation and migration

## Status (2026-12-01)

**Phases 0 and 1 are done.** Every credit-crate analytics function now exists in decikit under its spec name. The full suite passes (`3509 passed, 2 skipped`), `ty` is clean on the new modules (only errors that were already there remain), and nothing is committed yet. **Phases 2 and 3 have not started.** The decisions still needed are under [Open](#open).

| Phase | State | Tests |
|---|---|---|
| 0: Foundations, scorecard step repair | Done | `tests/types/test_bins.py`, `tests/pipeline/steps/scorecard/` |
| 1a binning | Done | `tests/analytics/binning/` (incl. the CP engine) |
| 1b metrics | Done | `tests/analytics/metrics/` |
| 1c scoring | Done | `tests/analytics/scoring/` |
| 1d selection | Done | `tests/analytics/selection/` (89) |
| 1e profiling, 1f sampling | Done | `tests/analytics/profiling/`, `tests/analytics/sampling/` (33) |
| 1g target | Done | `tests/analytics/target/` (86) |
| 1h featurisation | Done | `tests/analytics/featurisation/` (41) |
| 2: New spec functions | Not started | — |
| 3: Lending | Not started; 3b is blocked on the `loan_takeup` source | — |

## Context

`decikit.analytics` is mostly empty namespaces (`# TODO` `__init__.py`s). Only `scoring` has code, and it still uses credit-crate names. The design spec (`credit-crate-v2-design-spec/design-specification/decikit/`, catalogue in `data/funcs.yaml`, rules in `pages/function-design.typ` and `pages/package-layout.typ`) defines the target API: names, parameters, output columns and behaviour rules. Credit Crate (`dsp-team-bbc_credit-crate/src/credit_crate/analytics/`) has the working logic and most of the docstrings.

The goal is that every credit-crate analytics function exists in decikit under its spec name and signature, with the credit-crate logic where the spec keeps it, fixes where the spec changes it, and no Rust. The new spec functions follow in later phases.

The catalogue now also has a **`lending`** namespace: 22 functions added in spec commit `d3e8906`, with no other catalogue changes. All of them are new and have no credit-crate source. Their reference is the `loan_takeup` flow, which is not on this machine. They are planned in Phase 3.

Decisions already made:
- **Phase 1** migrates every existing credit-crate function. It also builds the few new functions those depend on (`iv`, `feature_scores`, `QuantileBinning`, `ManualBinning`, `scorecard`, `points`). New-only functions come in later phases: Phase 2 for the other namespaces and Phase 3 for lending.
- **PySpark is deferred.** Phase 1 covers Polars (Series, Expr, DataFrame, LazyFrame) and pandas.
- **Scoring follows the spec in full:** the `pdo`/`base_score`/`base_odds` renames, plus `scorecard`, `apply_scorecard`, `points` and `PointsStep`. `variable_points` is removed.
- **PSI takes a weight per population.** `psi`, `psi_table` and `select_by_psi` take `baseline_weight` and `current_weight` instead of one `weight`. This is already in the spec (`funcs.yaml` and the parameter vocabulary in `function-design.typ`).
- **Rust-backed functions lose their expression form.** `gini`, `roc_auc`, `psi` and `psi_table` take Series (Polars or pandas) and run as a LazyFrame query. The template is `gini_lazyframe` in `dsp-team-bbc_credit-crate/docs/benchmark/gini_benchmark.py:90-164`, which is benchmarked at 1.05–1.10x faster than the plugin from 1M rows up. These four have no `pl.Expr` overload, which differs from the spec's "or an expression for group_by().agg()".

Current repo state the plan must fix first: `decikit/analytics/scorecard/` is deleted in the working tree, but these still import it:
- `decikit/__init__.py:69,104` (`ScorecardConfig`)
- `decikit/pipeline/steps/_configurable.py:118` (the `"scorecard"` type tag)
- `tests/test_dispatchers.py:11-12`
- `tests/analytics/scorecard/*`
- `tests/pipeline/_engine/run/test_compiled_fallback.py:336`
- `decikit/_tooling/mcp/_scorecards.py` (reads `"type": "scorecard"` documents)

## Conventions (apply to every function)

**Layout.** One private module per function, `decikit/analytics/<namespace>/_<name>.py`, plus a `_<name>.pyi` stub. The namespace `__init__.py` re-exports the function and `decikit/analytics/__init__.py` re-exports every namespace, so users write `from decikit.analytics import gini`. Code that only binning uses lives in `binning/_methods/`. A module never imports a private name from another package.

**Decorator format.** Follow `decikit/analytics/scoring/_credit_score.py`:
- The first definition is `@decikit_function` and holds the full numpy docstring.
- Other input types are added with `@<name>.register def _<name>_<kind>(...)`, for example `_<name>_expr`, `_<name>_polars`, `_<name>_pandas`, `_<name>_lazy`.
- For a per-record function the first definition is the plain scalar kernel with `param()` defaults, so `FunctionStep.bind` compiles it (`pipeline/steps/_function.py:77`).
- For a row-spanning function the first definition is its main Polars form.

**Stub format.** Follow `_credit_score.pyi`: `class _<Name>(BaseStub)` with one `@overload def __call__` per registered type, then `<name>: _<Name>`. Only step functions (`credit_score`, `probability_default`, `apply_bins`, `points`) declare `bind`; `BaseStub` no longer carries it.

**Input and output types by function shape:**

| Shape | Primary | Also registered | Examples |
|---|---|---|---|
| Per record (step) | scalar kernel | `Expr`, `PolarsSeries`, `PandasSeries` | credit_score, probability_default, apply_bins, points |
| Column-wise, spans rows | `Expr` | `PolarsSeries`, `PandasSeries` | target_default, cohort |
| Former Rust (no Expr) | `PolarsSeries` → LazyFrame query | `PandasSeries` | gini, roc_auc, psi, psi_table |
| Tabular from columns | `PolarsSeries` → LazyFrame | `PandasSeries` (and `dict[str, Bins]` + frame for bin_table) | bin_table, iv, maturity_table, transition_matrix |
| Frame in, frame out | `PolarsLazyFrame` | `PolarsDataFrame` (`.lazy()…collect()`), `PandasDataFrame` (via Polars, keeps the index) | describe_*, filter_month_end, select_by_*, window_features, apply_scorecard |

A LazyFrame input returns a LazyFrame, which fixes credit-crate's `describe_*` returning eager frames. Pandas paths convert at the edges, as `_variable_points.py` does today.

**Spec rules applied everywhere:**
- A function never mutates its inputs.
- Missing values get their own labelled `missing` bin in binning, WOE, IV and PSI. Rank metrics drop missing values and say so in the docstring.
- Every function that counts rows takes an optional `weight` (default `None`, so counts are the default).
- Shares run 0–1. Output columns are snake_case (`missing_share`, `p25`, `bad_rate`).
- Thresholds are named `min_<metric>` or `max_<metric>`; durations are Polars duration strings.
- Parameter vocabulary follows `function-design.typ` §Parameter names: `target`, `prediction`, `default_flag`, `account`, `observation_date`, `open_date`, `data`, `bins`, `bands`, `n_bins`, `baseline`/`current`, `weight` (`baseline_weight`/`current_weight` for two populations).

**Docstrings.** Reuse the credit-crate numpy docstrings (Parameters, Returns, Notes, Examples), renamed to the spec vocabulary. Every example output is recomputed while writing, because the survey found wrong examples in `gini`, `roc_auc`, `woe_transform`, `credit_score` and `probability_default`. Each docstring says what changed from credit-crate, in one line under Notes, using the `comment` field from `funcs.yaml`.

**Shared bin machinery.** There is one bin-matching path:
- `decikit/types/bins.py` gains `Bins.from_cuts(cuts, special_values=None, closed="right", labels=None)`. It builds interval bins labelled `(-inf, 600]` (the format of credit-crate's `pl.cut` and Rust `fmt_edge`), one special bin per special value (exact match), and a `missing` bin (`MISSING_VALUE`).
- Public `apply_bins(feature, bins, to="woe"|"bin"|"index")` is the only place that turns Bins into a Polars expression. The order is special codes, then categories, then intervals, with `closed` respected.
- `bin_table`, `iv`, `psi`/`psi_table`, `fit_bins` and `apply_scorecard` all call it.
- This replaces credit-crate's `v, v+1` special-value edges, which put `v` in a bin with real values (a known bug).

## Phase 0: Foundations and repairing the scorecard deletion

1. Add `Bins.from_cuts` (and a `labels` property if needed) to `decikit/types/bins.py`. Test it in `tests/types/test_bins.py`.
2. Add the `binning = ["ortools"]` optional extra to `pyproject.toml`, put it in `all`, and add `"ortools": "binning"` to `_EXTRAS` in `decikit/_utils/optional_imports.py`. scipy is not added: `correlation_clusters` uses a small union-find instead of `scipy.sparse.csgraph`.
3. Rebuild the deleted scorecard step as `PointsStep` in `decikit/analytics/scoring/_points.py`:
   - Recover `scorecard/step.py` and `scorecard/_impl.py` from `git show HEAD:...`.
   - Keep the `BoundBin`, `ValuesBin`, `AdjustedVariable` and `ConstantScore` schema and the `Value[float]` params, so existing flow files and param tuning keep working.
   - Keep `type: "scorecard"` as the step's type tag, with `ScorecardConfig = PointsStep` as an alias.
   - Generalise the `_points` jitable matcher into a private bin-matching kernel in `scoring/`. The `apply_bins` step reuses that kernel through the public `points`/`PointsStep` import, not a private one.
4. Repoint the dangling imports: `decikit/__init__.py`, `_configurable.py:118`, `tests/test_dispatchers.py` (the `score`/`Scorecard` example becomes `points`/`PointsStep`) and `test_compiled_fallback.py:336`. Move `tests/analytics/scorecard/*` to `tests/analytics/scoring/test_points_step*.py`.
5. Check: `uv run pytest` is green before any migration starts.

## Phase 1: Migrate existing credit-crate functions (spec names)

Order follows dependencies: binning core → metrics → scoring → selection → profiling, sampling, target, featurisation. "cc" means the credit-crate path under `src/credit_crate/analytics/`.

### 1a. Binning (`analytics/binning/`)

| decikit | from cc | Logic and changes |
|---|---|---|
| `apply_bins(feature, bins, to="woe")` (step) | `binning/_woe_transform.py` | WOE now comes from `Bins` (fitted), with **no target**. Types: scalar kernel, Expr, Series, pandas. `.bind` uses a `Bindable` step on the shared kernel, because Bins is not a scalar argument. Output keeps the feature's name. A value in no bin goes to the missing bin. |
| `bin_table(feature, target, bins, weight=None)` | `binning/_iv_table.py` | Same formula: `woe = ln(((g+0.5)/(G+0.5)) / ((b+0.5)/(B+0.5)))` and `iv = woe·(g/G − b/B)` on unsmoothed shares. Columns: `bin, count, count_share, goods, bads, bad_rate, woe, iv`. `bins` accepts `Bins`, `list[float]` (through `from_cuts`) or `dict[str, Bins]` with a frame, which gives a long table with a `feature` column. Reports every bin of `Bins` in order, empty ones included; cc dropped empty bins. The Expr→struct form is deferred, as cc had none. |
| `fit_bins(feature, target=None, method=QuantileBinning(), special_values=None, weight=None)` → `Bins` | `binning/_find_bin_buckets.py` | Removes special values and nulls, asks the method for cuts, builds `Bins.from_cuts`, then sets each bin's `woe` from `bin_table` when a target is given. |
| `QuantileBinning(n_bins=10)` | `q_binning` branch | Quantiles at `i/n_bins` with `interpolation="nearest"`, de-duplicated, ints kept for integer features. Weighted quantiles when `weight` is given. |
| `ManualBinning(cuts, labels=None)` | `CPBinningConfig.user_splits_fixed` | Passes the cuts (or category groups) through. |
| `OptimalBinning(...)` | `optimisation/_cp_binning.py` `CPBinningConfig` | Spec fields only: `show_logs`, `user_splits_fixed` and the `*_heuristic` trends are dropped. |
| `_CPBinning` (private, `binning/_methods/_cp.py`) | `optimisation/_cp_binning.py` `CPBinning` | Ported as is, with ortools imported lazily via `wrap_import_errors`. Fixes for crashes the survey found: implement `max_p_value` (`find_pvalue_violation_indices` returns nothing; `test_proportions` has no `cls`) and `min_event_rate_diff` (the method it calls doesn't exist). `n_bins` is the number of pre-bins, set from the method rather than overloaded. Pure pre-bins are merged, not discarded. |

### 1b. Metrics (`analytics/metrics/`). Former Rust functions are Series only

| decikit | from cc | Logic and changes |
|---|---|---|
| `roc_auc(target, prediction, weight=None)` | `metrics/_roc_auc.py` (Rust `pl_roc_auc`) | Port `gini_lazyframe`: group by threshold, reverse cumulative TP and count, a closing `(0,0)` point, trapezoid rule. Missing values are dropped (cc raised). NaN when the target has no events or no non-events. Weighted: `cnt = Σw`, `pos = Σw·target`. Returns `float`. |
| `gini(target, prediction, weight=None)` | `metrics/_gini.py` | `2·roc_auc − 1`. Docstring fixed: the range is −1 to 1, and the example is 0.6667. |
| `psi_table(baseline, current, bins=None, baseline_weight=None, current_weight=None)` | `metrics/_psi_table.py` (Rust `pl_psi_w_bps`) | Each side is binned with `apply_bins(to="bin")` and counted separately, then joined on the bin, so lengths may differ (cc needed equal lengths). Shares are floored at 1e-4; `psi = (b−c)·ln(b/c)` per bin. `bins` defaults to `fit_bins(baseline, method=QuantileBinning(10))`. Missing is its own bin (cc panicked on nulls). Each side is weighted by its own `baseline_weight`/`current_weight` (counts are sums of weights; shares use the weighted totals). Columns: `bin, baseline_count, current_count, baseline_share, current_share, psi`. |
| `psi(baseline, current, bins=None, baseline_weight=None, current_weight=None)` | `metrics/_psi.py` | Sum of `psi_table.psi`. |
| `iv(feature, target, bins, weight=None)` (new, needed by selection) | — | Sum of `bin_table.iv`. Expr form deferred, as for bin_table. |

### 1c. Scoring (`analytics/scoring/`)

| decikit | from | Changes |
|---|---|---|
| `credit_score(probability_default, pdo=20, base_score=660, base_odds=15)` | current decikit and cc | Rename the params in the `.py`, `.pyi` and tests, and make them `float`. Same formula and clamp. Cast to `Int32` instead of `Int16`, which overflows for large `pdo` (the docstring already says Int32). Fix the Polars example: 714/667/582. |
| `probability_default(credit_score, pdo, base_score, base_odds)` | current decikit and cc | Same renames. Fix the Notes, which have `MAX_LOG_ODDS` the wrong way round (it floors PD at high scores), and the examples. |
| `scorecard(bins, coefficients, intercept, pdo=20, base_score=660, base_odds=15)` → `dict[str, ScoredBins]` (new, needed by apply_scorecard) | — | `factor = pdo/ln2`, `offset = base_score − factor·ln(base_odds)`, `points_ij = −(β_i·woe_ij + α/n)·factor + offset/n`. This matches the `credit_score` sign convention, where WOE = ln(good/bad). |
| `apply_scorecard(data, scorecard, only_total=False)` | `scoring/_variable_points.py` | Keeps all input columns (cc dropped them) and adds `{variable}_points` and `score`. Built on the same bin-matching code as `points`. Delete `_variable_points.py`/`.pyi` and its test. |
| `points(scorecard)` with `.bind` → `PointsStep` | Phase 0 | `@decikit_function(bind=PointsStep.bind)`. An equivalence test checks that `apply_scorecard` and `PointsStep.run` give the same total. |

### 1d. Selection (`analytics/selection/`)

| decikit | from cc | Changes |
|---|---|---|
| `feature_scores(data, target, baseline=None, current=None, n_bins=10, special_values=None, weight=None)` (new, base of select_by_*) | the metric code in `featurisation/_screen.py` and `_filter_*.py` | One row per feature: `feature, iv, gini, psi, missing_share`. IV is on `fit_bins(QuantileBinning(n_bins))`; Gini is absolute, with missing values dropped; PSI only when `current` is given. Keeps cc's `resolve_target` (str name or Series, a named target excluded). Categoricals are scored, not passed through. |
| `select_by_iv(data, target, min_iv=0.02, max_iv=None, n_bins=10, special_values=None, keep=None, weight=None)` | `featurisation/_filter_iv.py` | A thin filter over `feature_scores`; `bin_cuts` is dropped. Keeps column order and `keep`. A NaN/None/inf score is dropped (cc's `selected_columns` rule). |
| `select_by_gini(data, target, min_gini=0.05, max_gini=None, keep=None, weight=None)` | `featurisation/_filter_gini.py` | Same pattern. |
| `select_by_psi(baseline, current, max_psi=0.25, n_bins=10, special_values=None, keep=None, baseline_weight=None, current_weight=None)` | `featurisation/_filter_psi.py` | Same pattern. Bins come from the baseline (weighted by `baseline_weight`). The two weights are column names in their own frame and are never scored. A column missing from `current` is dropped. |
| `correlation_clusters(data, min_correlation=0.7, method="pearson", scores=None, weight=None)` | `featurisation/_corr_cluster.py` | Correlation through numpy; Spearman is Pearson on ranks; weighted covariance when `weight` is given. Linked when `|r| ≥ min_correlation`. Connected components by union-find; singletons are left out. Output `feature, cluster` (1-based), plus `is_best` (highest score) when `scores` is given. |

### 1e. Profiling (`analytics/profiling/`)

| decikit | from cc | Changes |
|---|---|---|
| `describe_numeric(data, special_values=None)` | `profiling/_describe_continues.py` | Columns: `feature, count, missing_count, missing_share, n_unique, mean, std, min, p01, p25, median, p75, p99, max, zero_count, negative_count, top_1, top_1_count, top_1_share`, plus `special_<code>_count` per special value. Special values are excluded from the distribution statistics. The duplicate `50%` (nearest) next to `median` is dropped. |
| `describe_categorical(data)` | `profiling/_describe_categorical.py` | String, Categorical, Enum and Boolean columns. `top_1..top_3` (level, count, share), plus `min_level_share`, replacing the second-mode tie rule. Null is not counted as a level. |

### 1f. Sampling (`analytics/sampling/`)

| decikit | from cc | Changes |
|---|---|---|
| `filter_month_end(data, observation_date, account)` | `featurisation/_filter_month_end.py` | Exactly one row per (account, year, month): the latest date, and on a tie the last row in input order (cc kept every tied row). Adds pandas. |

### 1g. Target (`analytics/target/`)

| decikit | from cc | Changes |
|---|---|---|
| `target_default(default_flag, account, observation_date, performance_window, definition="ever")` | `target/_target_default.py` | Keeps the month-end logic and the `(t, t+N]` window for `ever`, and `t+N` for `point_in_time`; the docstring is corrected to say so. Fixes: null when `t+N` is after the account's last observation (censored; cc gave 0), and null when the account is already in default at `t`. Returns `Int8`; pandas returns `Int8` with NA, not object. |
| `maturity_table(default_flag, account, observation_date, open_date=None, group_by=None)` | `target/_on_book_default.py` `on_book_default` | Months on book only (the broken `"days"` unit is dropped). Last observation per account per month. Columns: `*group_by, on_book, defaults, accounts, default_rate`, sorted by group, then `on_book`. Built as a LazyFrame `group_by`, not window-partition keys (cc's risky path). |
| `cohort(account, observation_date, open_date=None, period="month")` | `create_cohort` in `_on_book_default.py:334` | `start.dt.truncate("1mo"/"1q"/"1y")` returns a Date, replacing the 18-option string format. |
| `transition_matrix(arrears, account, observation_date, bands, performance_window, group_by=None)` | `target/_roll_rate.py` | Calendar based: every account and date `t` (its latest row that day) is joined to the same account at `t + performance_window`. Counts only; does not mutate `bands`. Labels `0`, `1-29`, …, `120+` with right-closed edges (fixes cc's `119+` off-by-one). Every from×to pair is present (zero-filled). Output `from_band` plus one column per to-band, Enum-ordered. |
| `roll_rate_table(transition_matrix, min_roll_forward_rate=0.5)` | `target/_roll_rate_metrics.py` | Normalises each row of counts. `roll_back_rate`, `milling_rate`, `roll_forward_rate`; `point_of_no_return = fwd ≥ min ∧ fwd > back ∧ fwd > milling`. Columns: `band, roll_back_rate, roll_forward_rate, milling_rate, point_of_no_return`. Reads band order from the Enum, so pandas input is re-cast. |

### 1h. Featurisation (`analytics/featurisation/`)

| decikit | from cc | Changes |
|---|---|---|
| `WindowFeature(feature, operation, window=None)` | `Rolling` NamedTuple | Frozen dataclass. Named `{feature}_{operation}_{window}`, or `…_all` when there is no window. Phase 1 operations: cc's `sum, mean, max, min, first, last`. |
| `Ratio(numerator, denominator)` | `Ratio` | No date or group fields. Named `{num}__per__{den}`. |
| `ratio_pairs(columns, operations=("sum","mean"), windows=("1mo","3mo","6mo"))` | `ratio_pairs` | Same grid: product, then ordered permutations. |
| `window_features(data, features, observation_date, account=None)` | `ratio_features` | `rolling(observation_date, period=window)`, closed right, so `(t−w, t]`, `.over(account)`. Fixes: the history check is per account (cc used the global minimum), a zero denominator gives null (cc gave ±inf), and the input row order is kept (cc re-sorted). The Spark path is dropped for now. |

## Phase 2: New spec functions (after Phase 1 is green)

Built in dependency order with the same conventions:
1. **binning:** `fit_binning` and `apply_binning` (loops over `fit_bins`/`apply_bins`), then `TreeBinning`.
2. **metrics:** `ks`, `gains_table`, `calibration_table` (binomial test and Hosmer–Lemeshow written without scipy where practical), `characteristic_table`.
3. **featurisation:** the remaining `WindowFeature` operations: `median, std, count, slope, cv, lag, delta, growth, time_since, current_run, longest_run`.
4. **selection:** `select_by_profile` (over `describe_*`), `select_by_correlation`, `vif`, `variable_clusters` + `_VarClus`. `select_by_lasso` waits on the spec's open decision (§2.4, no model fitting).
5. **sampling:** `split_sample`, `split_out_of_time`, `apply_exclusions`, `downsample`; `reject_inference` is low priority.
6. **scoring:** `reason_codes`.
7. Later: the `bin_table`/`iv` Expr→struct form, PySpark overloads, and visualisations (`plot_bin_table` and the maturity/vintage curves, outside analytics).

## Phase 3: Lending (`analytics/lending/`, all new, from `funcs.yaml` §lending)

A new namespace directory with the same one-module-per-function layout. It is re-exported from `decikit/analytics/__init__.py`. Most lending functions are per-record steps (`step: True`), so the first definition is a numba-compilable scalar kernel with `param()` defaults, as `credit_score` is. `Expr`, `PolarsSeries` and `PandasSeries` overloads are registered for development use and stubbed with `bind`.

**3a. Per-record kernels.** Each is plain arithmetic, so it comes first:

| Function | Notes |
|---|---|
| `rebased_amount(amount, from_periods_per_year=12, to_periods_per_year)` | `amount · from / to`. The required parameter sits after one with a default, so it is keyword-only (an open point). |
| `debt_to_income(obligations, gross_income)` | `None` when income is 0. |
| `disposable_income(net_income, expenses, obligations, minimum_expenses=0)` | `net − max(expenses, minimum_expenses) − obligations`; can be negative. |
| `exposure_headroom(max_exposure, existing_exposure, settled_exposure=0)` | `max(0, max − existing + settled)`. |
| `max_interest_rate(repo_rate, margin, multiplier=1, cap=None)` | `multiplier·repo + margin`, capped at `cap`. |
| `cost_of_credit(principal, instalment, term)` | `instalment·term − principal`. |
| `max_term_by_age(birth_date, observation_date, max_age)` | Whole months to the `max_age` birthday, floored at 0. Dates go through the engine's date type, to be checked against `pipeline/_engine/boundary/convert.py`. |
| `tiered_fee(amount, bracket, first_rate, excess_rate, cap=None)` | `first·min(amount, bracket) + excess·max(0, amount − bracket)`, capped, rounded to cents. |
| `offer_qualifies(min_loan, max_loan, max_instalment, affordable_instalment, max_exposure, minimum_amount=0)` | `bool`. |
| `minimum_expenses(gross_income, bands)` | `bands` is a `param_table()` (`pipeline/_engine/params/tables.py`) with columns `lower_bound, fixed_amount, share`. It finds the band, then `fixed + share·(income − lower)`. |
| `term_range(min_terms, max_terms)` and `loan_range(min_amounts, max_amounts)` | Return a `NamedTuple` (`min_term, max_term, has_term` and `min_loan, max_loan, has_loan`), which `FunctionStep` writes as fields. The spec's `list[column]` inputs need a design for a variable number of inputs (an open point). |
| `selected_total(values, selection, eligible=None)` | Takes list columns and a bitmask. It needs the nested/list column support in `types/nested.py` and a benchmark, as the spec comment asks. |

**3b. Loan maths:** `instalment`, `principal` (its exact inverse), `outstanding_balance` and `amortisation_table` (row spanning: Polars DataFrame from scalars, no step).
- They share one private annuity kernel in `lending/`, covering the rate factor, fee, insurance and broken-period interest.
- The spec requires `instalment` to match `loan_takeup` to the cent, so the order of operations must copy `loan_takeup`'s `instalment` and `rate_factors`. **This is blocked until the `loan_takeup` source is provided.** Until then the kernel follows the documented formula, and the to-the-cent equivalence test is marked pending.
- A round-trip test checks `principal(instalment(p)) == p` to the cent.

**3c. Offer search steps.** Each takes Steps and returns a Step, so each is a `Bindable` step builder, not a dispatched function:
- `max_offer` and `nearest_offer` are built on `pipeline/steps/_loop.py` `loop` (stop at the first accepted term). The spec notes that `optimise` can't stop early, so `loop` is used directly.
- `best_offer` and `offer_table` are built on `pipeline/steps/_optimise.py` `optimise`, and on `each`/`loop` that collects a list of structs.
- `best_settlement` needs `optimise` to compare a tuple of scores, plus block bounding. That is an engine extension, scoped separately and done last.
- Tests run each one through a pipeline on a small product ladder.

## Tests

One module per function: `tests/analytics/<namespace>/test_<name>.py`, using the `tests.testing` `TestCase`/`Parameters` harness as in `tests/analytics/scoring/test_credit_score.py`. A `{name: [values]}` column runs every registered signature (native, Polars, lazy, pandas).

Each function gets:
- **Parity cases against credit-crate.** Where the logic is unchanged, expected values come from running credit-crate in its own repo with `uv run` (read-only, to produce numbers) and are hard-coded. Known references:
  - `iv_table` docstring: −1.686399 and 0.843199.
  - `gini` example: 0.6667.
  - cc's commented-out `probability_default` and `target_default` cases (`src/tests/analytics/...`).
  - `src/tests/resources/iv_table_test_data.csv`.
  - The pandas `iv_table_pandas` in `docs/benchmark/iv_table_benchmark.py`.
- **Intentional-change cases**, each named after the fix: special values isolated, censored target is null, month-end ties, PSI with unequal lengths, a missing bin, no input mutation (assert the `bands`/`bins` list is unchanged).
- **Weight cases:** weight = 1 equals unweighted, and weight = 2 on a row equals duplicating it. For PSI, weighting only one side changes only that side's shares.
- **Equivalence:** the `points`/`PointsStep` total equals the `apply_scorecard` total, and the `apply_bins` step equals the `apply_bins` Expr.

## Verification

- `uv run pytest tests/analytics tests/types` after each namespace; `uv run pytest` in full at the end of Phase 0 and Phase 1 (catches broken imports from the scorecard move).
- `uv run ty check decikit/analytics` (`[tool.ty]` is configured), so the `.pyi` stubs and overloads type-check.
- A smoke script in the session (not committed): `from decikit.analytics import *`; run each function once on a Polars DataFrame, a LazyFrame and a pandas frame; `PointsStep` from `scorecard(...)` runs in a pipeline.
- `uv run python -c "import decikit"` stays fast (no ortools or numba import at module level from analytics).

## Conclusion: done and open

### Done

**Phase 0: foundations**
- The scorecard step is rebuilt as `PointsStep` in `decikit/pipeline/steps/scorecard/`, with its `"scorecard"` type tag and the `ScorecardConfig` alias kept. Every dangling import of the deleted `decikit/analytics/scorecard/` is repointed, and its tests moved to `tests/pipeline/steps/scorecard/`.
- `BinsStep` (type tag `"bins"`) is added for `apply_bins.bind`, along with `points_of` (scores one value).
- `Bins.from_cuts`, `Bins.from_categories`, `Bins.labels` and `Bins.with_woe` are added in `decikit/types/bins.py`.
- The `binning = ["ortools>=9.12"]` extra is added (also in `all`), and `"ortools": "binning"` in `_EXTRAS`. ortools 9.15 is installed in `.venv`.
- `decikit/analytics/_pandas.py` is the shared pandas → polars helper.

**Phase 1: migrated functions (spec names), all exported from `decikit.analytics`**

| Namespace | Functions | Replaces in credit-crate |
|---|---|---|
| binning | `fit_bins`, `bin_table`, `apply_bins` (step), `QuantileBinning`, `ManualBinning`, `OptimalBinning` (+ private `_CPBinning`) | `find_bin_buckets`, `iv_table`, `woe_transform`, `CPBinningConfig`/`CPBinning` |
| metrics | `gini`, `roc_auc`, `psi`, `psi_table` (no Rust, Series only), `iv` (new) | `gini`, `roc_auc`, `psi`, `psi_table` |
| scoring | `credit_score`, `probability_default` (renamed to `pdo`/`base_score`/`base_odds`), `scorecard` (new), `apply_scorecard`, `points` → `PointsStep` | `variable_points` (removed) |
| selection | `feature_scores` (new), `select_by_iv`, `select_by_gini`, `select_by_psi`, `correlation_clusters` | `filter_iv`, `filter_gini`, `filter_psi`, `corr_cluster` |
| profiling | `describe_numeric`, `describe_categorical` | `describe_continues`, `describe_categorical` |
| sampling | `filter_month_end` | `filter_month_end` (was in featurisation) |
| target | `target_default`, `maturity_table`, `cohort`, `transition_matrix`, `roll_rate_table` | `target_default`, `on_book_default`, `create_cohort`, `roll_rate`, `roll_rate_metrics` |
| featurisation | `WindowFeature`, `Ratio`, `ratio_pairs`, `window_features` | `Rolling`, `Ratio`, `ratio_pairs`, `ratio_features` |

**Verified against credit-crate.** I ran credit-crate's Rust plugin read-only to get reference numbers:
- `gini`, `roc_auc` and `psi` match to 1e-12.
- `bin_table` and `fit_bins` reproduce `iv_table` and `find_bin_buckets` exactly, on `tests/analytics/resources/iv_table_test_data.csv` (copied from credit-crate).
- `scorecard` points sum to `credit_score` of the model's PD.
- `PointsStep` equals `apply_scorecard`, and the `apply_bins` step equals `apply_bins` on an expression.
- Weight = 1 equals unweighted, and weight = 2 equals a duplicated row. For `QuantileBinning` this was checked exactly over 2000 random cases.

**Credit-crate bugs fixed**
- Special values are isolated: the `v, v+1` edge trick is gone.
- A censored `target_default` is null instead of 0, and an account already in default is null.
- `roll_rate` no longer mutates its bands, and the top-band off-by-one is fixed.
- `on_book_default(unit="days")` and `roll_rate(observation_start_date=...)` no longer crash.
- The CP options `max_p_value` and `min_event_rate_diff` work, and pure pre-bins are merged instead of their records being dropped.
- `filter_month_end` keeps one row on ties.
- `psi` accepts populations of different lengths and nulls.
- `describe_*` returns a LazyFrame for LazyFrame input and reports shares from 0 to 1.
- The `window_features` history check is per account, a zero denominator gives null, and row order is kept.
- Wrong docstring examples are corrected: `gini`, `roc_auc`, `woe_transform`, `credit_score`, `probability_default`.

**Defaults applied** (the original open points; reopen any of these if the spec says otherwise)
- `bin_table` reports every bin, empty ones included, and an empty bin's WOE is 0 (neutral).
- `credit_score` returns Int32 (Int16 overflowed). `pdo`, `base_score` and `base_odds` stay annotated `int`, because the dispatcher's `isinstance` check would reject `pdo=20` for a `float` annotation.
- `correlation_clusters` links pairs at `|r| >= min_correlation`.
- A `target_default` window is censored when `t + performance_window` is after the account's last observation.
- In `scorecard`, a value in no bin scores the points of a neutral WOE (0).
- `select_by_*` pass through columns their metric cannot score, as cc did.
- `feature_scores` leaves its PSI column unweighted (see open decision 2).

**Spec updated:** PSI takes `baseline_weight`/`current_weight` (decided 2026-12-01). This changed `funcs.yaml`, the parameter vocabulary in `function-design.typ`, and the rebuilt `main-v2.pdf`. `decikit.pdf` was not rebuilt.

### Open

**Decisions needed**
1. **NaN in `PointsStep`.** The kernel scores NaN in the last interval, as the old polars scorecard did. `apply_bins` and `apply_scorecard` treat NaN as missing. Should the kernel treat NaN as missing too? That would change existing scorecard results.
2. **`feature_scores` weights for PSI.** Should it take `baseline_weight`/`current_weight` like `select_by_psi`? The spec gives it one `weight`.
3. **`target_default` gaps.** A window that is fully observed but has no rows is null, as in cc. Should `ever` give 0 instead?
4. **`transition_matrix` inputs.** It takes Series only. Should it also take an Expr or a frame?

**Blocked**
- **The `loan_takeup` source.** It is needed for the to-the-cent `instalment`/`principal` equivalence (Phase 3b) and to confirm the `tiered_fee` and `minimum_expenses` rules.

**Remaining work**
- **Phase 2** (new spec functions):
  - `fit_binning` and `apply_binning`, then `TreeBinning`.
  - `ks`, `gains_table`, `calibration_table` and `characteristic_table`.
  - The remaining `WindowFeature` operations (they raise `NotImplementedError` today).
  - `select_by_profile`, `select_by_correlation`, `vif` and `variable_clusters`. `select_by_lasso` waits on the spec's model-fitting decision.
  - `split_sample`, `split_out_of_time`, `apply_exclusions`, `downsample` and `reject_inference`.
  - `reason_codes`.
- **Phase 3** (lending): 3a kernels, 3b loan maths (blocked, see above) and 3c offer-search steps.
- **Later:**
  - The `bin_table`/`iv` Expr→struct form.
  - PySpark overloads.
  - Visualisations (`plot_bin_table` and the maturity/vintage curves).
- **Phase 3 design defaults to confirm before starting:**
  - Lending money stays `float` rounded to `decimals`.
  - `term_range`/`loan_range` take fixed keyword bounds until `bind` supports a list of inputs.
  - `rebased_amount`'s `to_periods_per_year` is keyword-only.

**Known issues**
- `uv run` fails in this repo: the git tag `qa-0.1.dev6` doesn't match hatch-vcs' `tag_regex`. Use `.venv/bin/python -m pytest` (or `uv run --no-sync`) until the tag or the regex is fixed.
- Errors that `ty` already reported remain in `scoring/_probability_default.py:111`, `types/bins.py:93`, `analytics/trees|tables` and the `type`-override pattern shared by the configurable steps.
- The CP engine drops cc's pre-pruning of the ascending and descending trends (its indices looked wrong), so solves may be slower on large pre-bin counts. The `peak` and `valley` trends are only checked to solve, not for shape.

## Execution notes: Phases 0 and 1 (2026-12-01)

What was built differently from the plan above, and why:

- **The scorecard step lives in `decikit/pipeline/steps/scorecard/`**, not `analytics/scoring/` (Phase 0 step 3). Both `apply_bins.bind` (binning) and `points.bind` (scoring) need the bin-matching step, and the spec's package layout already puts the scorecard step under `pipeline/steps`. Both type tags load lazily from `_configurable.py`.
- **Step outputs.**
  - `PointsStep.from_bins` / `points.bind` write `{variable}_points` and `score`, the same columns `apply_scorecard` writes. Loaded documents keep their own `value_output_name` (default `{variable_name}_score`).
  - `apply_bins.bind` writes `{feature}_woe` or `{feature}_index`. A label output is not a step.
- **CP engine** (`binning/_methods/_cp.py`): pre-bin quantiles are unweighted, and there are 20 pre-bins.
- **`QuantileBinning` with weights** applies polars' "nearest" rule, `floor(q·(n−1) + 0.5)`, over cumulative weight.
- **profiling:**
  - Special-value counts are named `special_m999_count` (for `-999`).
  - Percentiles use linear interpolation.
  - `min`, `max` and `top_1` are Float64.
- **selection:** shared helpers live in `selection/_screen.py`.
- **featurisation:** a `WindowFeature` without a window looks back `36500d` (all history).
- **target:**
  - In `transition_matrix`, a month-end date is moved to the month-end of the target month for `"mo"`, `"q"` and `"y"` windows, so 29 Feb + 1mo matches 31 Mar.
  - Band labels are `0`, `1-30`, `31-60`, `61-90`, `91+` for edges `[0, 30, 60, 90]`.
  - In `roll_rate_table`, a band with no accounts has null rates (cc gave 0), and the threshold is `>=`.
  - In `target_default`'s monthly mode, "in default at t" means the month-end flag.
