---
icon: lucide/folder-tree
---

# Package layout

`decikit/` is one installable package of about 320 Python files. Three rules shape it: a leading underscore marks
anything private, public packages are thin, and imports only go down a five-level layer map. A test file,
`tests/test_conventions.py`, checks all three on every run, together with a 500-line limit per file and two rules for
the kernel cache. The picture of how the layers fit together is on the [architecture overview](index.md).

## The three layout rules

The rules come from the Python API redesign, which was implemented on 2026-10-06; the reasons are in
`docs/design_decisions/decisions/api-layout.md`.

1. A leading underscore anywhere in a path means private. `decikit/pipeline/_engine/run/state.py` and
   `decikit/lab/checks/_run.py` are private; so is everything under `decikit/pipeline/_engine/` and `decikit/_tooling/`.
   Inside a private package, files keep plain names, because the package's underscore already says it. Every public
   module defines `__all__`.
2. Public packages are thin. A public package is an `__init__.py` (plus any public subpackages, such as
   `lab.experiments.metrics`) over `_`-prefixed implementation files. Users import from the package, never from one of
   its files.
3. Layers only import downward. Within one layer an import is allowed if it forms no cycle between packages. A module
   imports another top-level package only through its public names: no `_` module or `_` name below that package's top
   level, so `decikit.pipeline._engine` is for `decikit/pipeline/` alone. The private top-level units (`_utils`,
   `_settings`) are shared infrastructure that any layer above them may import.

There are no compatibility shims. When a name moves, its callers change in the same commit.

<div class="diagram" markdown>
![The lab/checks package: a public __init__.py re-exporting names from private _base.py, _report.py and _run.py; user code imports the package; tests may import private files](../../assets/diagrams/arch-public-package.svg)

*A thin public package. `decikit.lab.checks` exports eleven names; five private files and the private `_builtin/`
package hold the code.*
</div>

Rule 2 has a few deliberate exceptions where a module is itself the public unit. `decikit.types` is a package of public
modules (`text`, `decimal`, `nested`, `measures`, `bins`, `variables`, `data_frame`, `numba_intrinsics`), because a
function is reached through its module (`decimal.round(...)`). The document grammars are public too:
`decikit.analytics.trees.schema` (a package) and `decikit.analytics.tables.schema` (a module) hold the classes you build
a tree or table from in Python. `decikit.pipeline.ir`, `decikit.pipeline.registry`, `decikit.lab.debug`,
`decikit.lab.trace` and `decikit.lab.experiments.callbacks` are public modules.

## The layer map

Each top-level unit (a package or a top-level module) has a layer, written as `LAYERS` in `tests/test_conventions.py`.
Each unit sits at the lowest layer its imports allow:

| Layer | Units | What it is for |
|---|---|---|
| L4 tooling | `_tooling`, `serving`, `__main__` | the HTTP server and the programs `decikit` launches: the CLI, the MCP server, the editor bridge. `decikit.serving` is the public home of `RequestHandler` |
| L3 lab | `lab` | everything done to a flow away from serving |
| L2 analytics | `analytics`, `_settings` | model-development functions and the tree and table step types; environment settings, which build a `pipeline.config` store |
| L1 core | `pipeline` | write, run and debug a pipeline: steps, the IR, the engine, params, the config store, the type-tag registry |
| L0 foundation | `__init__`, `exceptions`, `types`, `_utils`, `visualisations` | what every layer above may use |

The main downward paths, without the exceptions:

```mermaid
flowchart TB
    tooling["L4 · _tooling"]:::tool --> lab["L3 · lab"]:::tool
    tooling --> pipeline
    lab --> analytics["L2 · analytics"]:::authoring
    lab --> pipeline["L1 · pipeline"]:::engine
    analytics --> pipeline
    settings["L2 · _settings"]:::data --> pipeline
    pipeline --> found["L0 · exceptions · types · _utils"]:::neutral
    analytics --> found
    classDef authoring fill:#fff1e0,stroke:#f57c00,color:#7c2d00,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef data fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
    classDef tool fill:#ede9fe,stroke:#7c3aed,color:#4c1d95,stroke-width:1.5px;
    classDef neutral fill:#f3f4f6,stroke:#6b7280,color:#1f2937,stroke-width:1.5px;
```

The edges that break the rules are accepted exceptions, each with a reason in `tests/conventions_allowlists.py`:

- Five upward imports (`UPWARD_IMPORT`). `decikit.pipeline` exports `TreeConfig` and `DecisionTableConfig`, which live in
  `analytics` and load on first use; the flow-file loader turns an expression condition into a tree through
  `decikit.analytics.trees`; and `_utils/function_dispatch.py`, the dispatcher behind the analytics functions, binds
  them as steps through `pipeline.steps`.
- No same-layer cycles (`LAYER_CYCLE` is empty).
- 68 private imports cross package lines (`PRIVATE_IMPORT`): `lab` and `_tooling` reading engine internals that have no
  public home (the resolved plan, param merging, `import_flow`), the tree and table steps in `analytics` built on engine
  internals, and the compiler reading the numba types in `decikit/types/`.

## Public and private

| Kind | Examples | Promise |
|---|---|---|
| The authoring namespace | `decikit.pipeline` (33 names) | what you write in a pipeline file; one canonical path per name |
| Companion packages, one per task | `decikit.lab.checks`, `decikit.lab.diff`, `decikit.pipeline.config`, `decikit.analytics.binning` | small `__all__` (at most 25 names unless allowlisted) |
| Facades over the engine | `decikit.pipeline.ir`, `decikit.lab.debug`, `decikit.lab.trace` | the engine's types for step authors and tools, without importing `_engine` |
| Public modules | `decikit.types.decimal`, `decikit.analytics.tables.schema`, `decikit.lab.experiments.callbacks` | the module is the unit users import |
| Private | `decikit.pipeline._engine`, `decikit._utils`, `decikit._tooling`, any `_file.py` | no stability promise; tests may import it |

`decikit` itself exports only `__version__` and the errors and warnings. `__all__` alone hides nothing: `dir()` and deep imports
still work. The underscore is what IDEs, `help()` and the docs skip, and what a test can check. Three packages are
allowed past the 25-name budget, all in `BIG_ALL`: `decikit.pipeline` ("the authoring vocabulary is one namespace by
design"), `decikit.analytics` (every analytics function importable from one place) and `decikit.analytics.trees.schema`
("the document grammar is public by design").

`import decikit.pipeline` stays light. `decikit/pipeline/__init__.py` resolves the engines, `Executable`, `TreeConfig`,
`DecisionTableConfig` and `ScorecardConfig` through a module `__getattr__` on first use, because their modules import
numba; `decikit.types` does the same for its exports.

## Every package

Directories that hold no Python file are left out.

### Top level

| File | Layer | Purpose |
|---|---|---|
| `__init__.py` | L0 | `__version__` and the errors; the authoring vocabulary lives in `pipeline/__init__.py` |
| `__main__.py` | L4 | `python -m decikit` runs the CLI |
| `serving.py` | L4 | `RequestHandler`, re-exported from `_tooling/serving/` for projects to subclass |
| `GUIDE.md` | | the getting-started guide `decikit guide` prints; `tests/test_guide.py` runs every example in it |
| `exceptions.py` | L0 | `DecikitError` and its subclasses, `FallbackWarning` and the other warnings |
| `_settings.py` | L2 | `DECIKIT_*` environment settings, read lazily by `get_settings()` |

### L0: `types/`, `_utils/`, `visualisations/`

| Path | Purpose |
|---|---|
| `types/__init__.py` | re-exports each domain's type: `Text`, `Currency`, `Decimal`, `Columnar`, `Struct`, `Percent`, `Duration`, `FieldMetadata` |
| `types/text/`, `types/decimal/` | `Text`; `Decimal`, `Currency`, `Rounding`, `round`, `round_float`; each with its numba type in `_numba.py` and its overloads in `_operators.py` |
| `types/nested.py`, `types/measures.py` | `Columnar[Item]` and `Struct[Item]`; `FieldMetadata`, `Percent`, `Duration`, `DecimalSpec`, `metadata_of` |
| `types/bins.py`, `types/variables.py`, `types/data_frame.py` | `Bin`, `FeatureBins`, `Bins`, `Scorecard`; `SpecialValue`; aliases for the polars, pandas and Spark frame types |
| `types/_numba.py`, `types/_operators.py` | `_numba.py` imports the three `_operators` modules for their registrations and computes `SALT` over every `.py` file under `decikit/types/`; `_operators.py` holds the float and int overloads |
| `types/numba_intrinsics.py` | intrinsics that load from, and call through, raw addresses |
| `types/_serde/` | `FrameDoc` and `PolarsSchema`: frames and polars dtypes as JSON |
| `_utils/` | `suggest.py` (did-you-mean), `optional_imports.py` (`wrap_import_errors`), `function_dispatch.py` (`decikit_function`, the dispatcher behind the analytics functions), `keys.py`, `project.py` |
| `visualisations/` | `PlotBuilder` |

[Foundation packages](foundation.md) covers them in depth.

### L1: `pipeline/`

| Path | Purpose |
|---|---|
| `__init__.py` | the authoring vocabulary: the step constructors, `param`, the engines, `load_flow` |
| `ir.py` | facade: node and declaration classes, `to_ir`, `step_map`, `iter_nodes`, `check_name`, `check_id` |
| `registry.py` | `BaseRegistryModule`: type tags for pluggable documents, with entry-point lookup |
| `steps/` | `Step` and the constructors (`step`, `flow`, `dag`, `branch`, `loop`, `each`, `optimise`, `frame_step`), `ConfigurableStep`, `Bindable`, `ParamRef`, `helper`, `allow_fallback`, `_entry.py` (`import_flow`). Only ways to compose and extend steps: a step built for an analytics function lives in its analytics namespace |
| `steps/expr/` | `parse`, `Expr`, `ExprError`: a closed arithmetic grammar for computed tree features, evaluated as postfix rows |
| `steps/flowfile/` | `load_flow`, `read_flow`, `components`: YAML or JSON flow files as ordinary steps |
| `config/` | `ConfigStore`, `JsonFileStore`, `Version`, `VersionPart`, `VersionedConfig` |
| `_engine/` | `ir/`, `wiring/`, `params/`, `run/`, `compile/`, `boundary/`, `polars/`, `debug/`, `trace/`, plus `types.py`, `codec.py`, `concurrency.py` |

[Steps and the IR](steps-and-ir.md), [Config store](config-store.md) and the [engine](engine/index.md) pages cover
each folder.

### L2: `analytics/`

| Path | Purpose |
|---|---|
| `__init__.py` | every analytics function, `from decikit.analytics import gini` |
| `binning/`, `featurisation/`, `lending/`, `metrics/`, `profiling/`, `sampling/`, `scoring/`, `selection/`, `target/` | model-development functions, one package per modelling stage |
| `binning/_bins_step.py`, `binning/schema.py`, `binning/_kernels.py` | `BinsStep` (what `apply_bins.bind` makes); the public bin-variable grammar (`ScoredVariable`, `BoundBin`, `ValuesBin`, `DefaultBin`) shared with scorecards; the bin-matching kernel |
| `scoring/_points_step.py`, `scoring/schema.py`, `scoring/_kernels.py` | `PointsStep` and `ScorecardConfig` (what `points.bind` makes); the public scorecard grammar, which re-exports binning's; the adjust, constant and total kernels |
| `trees/` | `TreeConfig`, `expr_condition`, the encoder, the one compiled walker (`_walker.py`) and its Python twin; `schema/` is the public tree grammar |
| `tables/` | `DecisionTableConfig`, the encoder, the one compiled matcher (`_matcher.py`) and its Python twin; `schema.py` is the public table grammar |
| `_managers.py`, `_pandas.py` | `BoundFunction`, the step an analytics function binds to; pandas at the edges |

### L3: `lab/`

| Path | Purpose |
|---|---|
| `__init__.py` | `describe`, `resolve_step`, `source_location`, the refs, `CONTRACT_VERSION` |
| `_refs.py`, `_describe.py` | `FlowRef`, `StepRef` and the other refs; `describe()`: nodes from the IR, data edges from the resolved plan |
| `_load.py`, `_formats.py`, `_input.py` | `read`, `scan`, `LoadedData`, `LoadError`, `InputFingerprint` |
| `checks/` | `run`, the `Check` root, findings; `_builtin/` is the catalogue |
| `diff/` | `structure`, `outputs`, `revisions`, `prove` |
| `testing/` | `assert_equivalent`, `corpus`, `no_recompile` |
| `experiments/` | `run`, `start`, definitions and results; `callbacks.py`, `metrics/`, `plots/`, `report/` |
| `debug.py`, `trace.py` | facades over the engine's debug session and trace sink |

See [the lab](lab/index.md).

### L4: `_tooling/`

| Path | Purpose |
|---|---|
| `serving/` | `RequestHandler` and the request parsing, response formats, HTTP errors and `_servers/` app factories behind `decikit serve` |
| `cli/` | the `decikit` command: `guide`, `ids`, `build`, `serve`, `mcp`, `template`, `check`, `diff`, `run`; `templates/` is the starter project |
| `mcp/` | the MCP server and its tools |
| `bridge/` | the editor bridge, run as `python -m decikit._tooling.bridge` |

See [Serving](serving.md), [Tooling](tooling.md) and [Editor bridge](editor-bridge.md).

## How the tests enforce it

`uv run pytest tests/test_conventions.py -q` runs eleven tests. All but the last two only read source with `ast`.

| Test | Checks | Allowlist |
|---|---|---|
| `test_no_file_over_500_lines_unless_allowlisted` | no `.py` file over 500 lines | `LONG_FILE` (2) |
| `test_no_references_to_docs_or_experiments` | no `doc 03`, `§` or `EXPERIMENTS` in code | none |
| `test_public_modules_define_all` | every module with no `_` segment has `__all__` | `NO_ALL` (3) |
| `test_public_packages_stay_within_all_budget` | a public package's `__all__` has at most 25 names | `BIG_ALL` (3) |
| `test_no_private_imports_across_packages` | a `_` module or `_` name below `decikit.<a>` imported only inside `decikit/<a>/` | `PRIVATE_IMPORT` (68) |
| `test_every_top_level_package_has_a_layer` | every top-level unit is in `LAYERS` | none |
| `test_imports_only_go_down_the_layer_map` | no import from a lower layer into a higher one | `UPWARD_IMPORT` (5) |
| `test_no_import_cycles_between_packages_in_a_layer` | no cycle between units of one layer | `LAYER_CYCLE` (0) |
| `test_runners_and_executable_keep_no_per_call_state` | runner, `Executable` and `PolarsExecutable` methods never write `self` outside `__init__`, the locked `_compile`/`_build` and `with self._lock:` | `SHARED_STATE` (1) |
| `test_kernel_decorators_live_in_files_the_cache_salt_covers` | numba `@overload`, `@intrinsic`, `@register_jitable` and type registrations only in files `SALT` hashes | `KERNEL_DECORATOR` (4) |
| `test_cache_salt_covers_every_file_of_the_types_package` | `SALT` is the version plus a sha256 over every `.py` file under `decikit/types/` | none |

Every allowlist test also fails on a stale entry, so an allowlist can only shrink. Each import is classified like this:

```mermaid
flowchart TB
    imp["an import in decikit/a/..."]:::neutral --> isdec{"imports decikit.*?"}:::ir
    isdec -->|no| ok["ignored"]:::neutral
    isdec -->|yes| up{"layer of target<br/>above layer of a?"}:::ir
    up -->|yes| upa{"in UPWARD_IMPORT?"}:::ir
    upa -->|no| fail1["fail: move it down"]:::error
    upa -->|yes| priv
    up -->|no| priv{"private segment or name<br/>in another package?"}:::ir
    priv -->|yes| pa{"in PRIVATE_IMPORT?"}:::ir
    priv -->|no| cyc{"same layer and<br/>forms a cycle?"}:::ir
    pa -->|no| fail2["fail: import the public name"]:::error
    pa -->|yes| cyc
    cyc -->|yes, not in LAYER_CYCLE| fail3["fail: break the cycle"]:::error
    cyc -->|no| pass["passes"]:::engine
    classDef ir fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef error fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.5px;
    classDef neutral fill:#f3f4f6,stroke:#6b7280,color:#1f2937,stroke-width:1.5px;
```

The walker resolves relative imports, counts imports nested inside functions and `TYPE_CHECKING` blocks, and treats
`from decikit.x import y` as an import of the module `decikit.x.y` when that file exists, so an allowlist key names a
module, never a class.

!!! note "Allowlist keys must be what the walker records"
    `decikit/lab/_describe.py` imports `from decikit.pipeline._engine.wiring import Plan, resolve`, which the walker
    records as `lab._describe -> pipeline._engine.wiring` and `lab._describe -> pipeline._engine.wiring.resolve`; those
    are the two keys in `PRIVATE_IMPORT`. A key naming a class (`..._engine.wiring.Plan`) matches nothing, so the import
    fails the test and the key is reported as stale.

`KERNEL_DECORATOR` holds four files outside `decikit/types/`, each with the reason it is safe: the fused kernel's body
intrinsic in `pipeline/_engine/compile/kernel.py` is never disk-cached, the bin-matching `@register_jitable` helper in
`analytics/binning/_kernels.py` is covered by its callers' fingerprint, and `analytics/tables/_matcher.py` and `analytics/trees/_walker.py` hold `match`
and `walk`, whose `cached_njit` caches are keyed by every file of the directories they compile from.

## Extension points and entry-point groups

Eight pydantic base classes are registry roots (`BaseRegistryModule, root=True`). A subclass registers itself by
import path and by its `type: Literal[...]` alias, a document names it by either, and an installed package can ship
one without the user importing it, by declaring an entry point in the group `decikit.<group>`:

| Root | Where | Entry-point group | Built-ins load lazily from |
|---|---|---|---|
| `ConfigurableStep` | `pipeline/steps/_configurable.py` | `decikit.steps` | `tree`, `decision_table`, `scorecard`, `bins` |
| `ConfigStore` | `pipeline/config/_store.py` | `decikit.config_stores` | |
| `Engine` | `pipeline/_engine/run/engines.py` | `decikit.engines` | none: `interpreted`, `stepped`, `fused` and `polars` are defined with the root |
| `Node` (flow-file nodes) | `pipeline/steps/flowfile/_schema.py` | none | |
| `Check` | `lab/checks/_base.py` | `decikit.checks` | the `_builtin/` catalogue, by alias |
| `Metric` | `lab/experiments/metrics/_base.py` | `decikit.metrics` | |
| `Plot` | `lab/experiments/plots/_base.py` | `decikit.plots` | |
| `Block` | `lab/experiments/report/_blocks.py` | `decikit.blocks` | |

```toml
# in the plugin package's pyproject.toml
[project.entry-points."decikit.steps"]
markup = "credit_risk.steps:Markup"
```

The entry-point name is the type tag. `ConfigurableStep.resolve("markup")` misses the registry, loads the entry point,
and returns the class only if it registered under that root. [Foundation packages](foundation.md) traces the lookup.

Other extension points take a plain subclass, a decorator or a callable:

- A new step type subclasses `ConfigurableStep` and implements `to_ir`, with `ctx.call` for one function per row,
  `ctx.expand` to assemble other steps, or the `decikit.pipeline.ir` kit to build row nodes by hand.
- `@helper(signatures=...)` marks a function a compiled step calls; `@allow_fallback` accepts a Python step.
- `FieldMetadata` subclasses say what a value measures, for the debugger to format it.
- `RequestHandler` methods ending in `_fn` are overridden in a project's `inference.py`.
- `Callback` (`decikit.lab.experiments.callbacks`) is a plain class on purpose, because callbacks are not saved with
  an experiment definition.
- A trace `Adapter` is a plain callable that receives decoded trace events from a `TraceSink`.

Engines are a registry root (`Engine`), so a package can add one; the IR node types are a closed set.

## Where a new feature goes

```mermaid
flowchart TB
    q["new code"]:::neutral --> a{"needed by every layer,<br/>imports nothing above L0?"}:::ir
    a -->|yes| l0["L0: exceptions, types,<br/>or a private _utils module"]:::neutral
    a -->|no| b{"part of writing or<br/>running a pipeline?"}:::ir
    b -->|"a step type"| st["pipeline/steps/, analytics/<br/>or a ConfigurableStep plugin"]:::authoring
    b -->|"how the IR runs"| en["pipeline/_engine/"]:::engine
    b -->|no| c{"done to a flow<br/>away from serving?"}:::ir
    c -->|yes| lab["a lab/ subpackage<br/>with a thin __init__.py"]:::tool
    c -->|no| d{"a program users launch<br/>or the server?"}:::ir
    d -->|yes| tl["_tooling/"]:::tool
    classDef authoring fill:#fff1e0,stroke:#f57c00,color:#7c2d00,stroke-width:1.5px;
    classDef ir fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef tool fill:#ede9fe,stroke:#7c3aed,color:#4c1d95,stroke-width:1.5px;
    classDef neutral fill:#f3f4f6,stroke:#6b7280,color:#1f2937,stroke-width:1.5px;
```

| Feature | Goes in | Because |
|---|---|---|
| a function users call inside a step, compiled too | `decikit/types/<domain>/__init__.py`, written once with `@register_jitable` | one source for the Python and the kernel side |
| an operator or builtin that must answer as Python does in a kernel | `decikit/types/<domain>/_operators.py` | the overloads sit beside their type, and `SALT` covers every `.py` file under `decikit/types/` |
| a new kind of configurable step | a private `_<name>_step.py` in the analytics namespace it belongs to, re-exported by the namespace `__init__.py`, and a lazy alias in `pipeline/steps/_configurable.py` naming that public namespace package | the built-ins use the same extension point as a plugin; `test_conventions.py` checks the module, the export and the alias |
| a new check | `lab/checks/_builtin/<family>.py` and an alias in the lazy table in `lab/checks/_base.py` | checks are registry modules with stable codes |
| a new experiment metric, plot or report block | `lab/experiments/metrics/`, `plots/` or `report/` | each is a registry root that experiment JSON names |
| a new CLI command | `_tooling/cli/_<command>.py`, added to the group in `cli/__init__.py` | launched, never imported |
| a new engine | a subclass of `Engine` (a numba one supplies a runner from `pipeline/_engine/run/runners/`), or an entry point in `decikit.engines` | engines are a registry root; the tag in `type` is all a document or `DECIKIT_API__ENGINE__TYPE` needs |

A file that grows past 500 lines splits into a package: `foo.py` becomes `foo/__init__.py` plus files, the shape
`lab/checks/_builtin/numeric/` has.
