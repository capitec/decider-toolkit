"""Accepted exceptions to each convention rule, one reason per entry."""

LONG_FILE: dict[str, str] = {  # {path relative to decikit/: reason}
    "_utils/function_dispatch.py": "the dispatcher, its type matching and its step binding in one module; split pending",
    "analytics/trees/_encode.py": "one encoder from a tree to the walker's arrays and declarations; split pending",
}

NO_ALL: dict[str, str] = {  # {module path relative to decikit/: reason}
    "analytics/tables/functional.py": "a placeholder holding a TODO note, no code yet",
    "analytics/trees/functional.py": "a placeholder holding a TODO note, no code yet",
    "lab/workflows/__init__.py": "a placeholder holding a TODO note, no code yet",
}

BIG_ALL: dict[str, str] = {  # {package path relative to decikit/: reason}
    "pipeline": "permanent: the authoring vocabulary is one namespace by design",
    "analytics": "permanent: every analytics function is importable from decikit.analytics by design",
    "analytics/trees/schema": "permanent: the document grammar is public by design",
}

PRIVATE_IMPORT: dict[str, str] = {  # {"importer -> imported": reason}
    # the public facades over the engine
    "lab.debug -> pipeline._engine.debug": "permanent: decikit.lab.debug is the public home of the session and its events",
    "lab.debug -> pipeline._engine.debug.hot": "permanent: decikit.lab.debug is the public home of ModuleWatcher",
    "lab.trace -> pipeline._engine.trace": "permanent: decikit.lab.trace is the public home of the trace sink and events",
    # the compiler and the numba forms of the value types
    "pipeline._engine.compile.njit -> types._numba": "importing it registers the overloads before anything compiles",
    "pipeline._engine.compile.disk_cache -> types._numba": "SALT keys the disk cache and has no public home",
    "analytics.tables._matcher -> pipeline._engine.compile.disk_cache": "cached_njit has no public home",
    "analytics.trees._walker -> pipeline._engine.compile.disk_cache": "cached_njit has no public home",
    "pipeline._engine.compile.njit -> types.decimal._numba": "the compiler types a Decimal value as DecimalType",
    "pipeline._engine.compile.njit -> types.text._numba": "the compiler types a Text value as SPAN",
    "pipeline._engine.compile.kernel -> types.decimal._numba": "the kernel body types a Decimal value as DecimalType",
    "pipeline._engine.compile.kernel -> types.decimal._operators": "the kernel body rescales a Decimal output with store_as",
    "pipeline._engine.compile.kernel -> types.text._numba": "the kernel body types a Text value as SPAN",
    "pipeline._engine.compile.rows -> types.text._numba": "a Columnar str field is an array of spans",
    "pipeline._engine.boundary._arrow.nested -> types.text._numba": "nested Arrow strings are read as arrays of spans",
    # JSON forms of frames and dtypes
    "pipeline -> types._serde.schema": "permanent: decikit.pipeline is the public home of PolarsSchema",
    "pipeline._engine.ir.context -> types._serde": "FrameDoc, a table's inline rows, has no public home",
    "pipeline.steps._values -> types._serde": "FrameDoc, a table's inline rows, has no public home",
    "analytics.trees.schema._output_types -> types._serde.schema": "ExplicitType has no public home",
    "analytics.trees.schema.tree -> types._serde": "TStruct has no public home",
    "analytics.trees.schema.tree -> types._serde.schema": "ExplicitType and handle_type have no public home",
    # bins
    "analytics.binning._apply_bins -> types.bins._missing_index": "the bin readers are shared with BinsStep and have no public home",
    "analytics.binning._apply_bins -> types.bins._values": "the bin readers are shared with BinsStep and have no public home",
    "analytics.binning._bins_step -> types.bins._missing_index": "the bin readers are shared with apply_bins and have no public home",
    "analytics.binning._bins_step -> types.bins._values": "the bin readers are shared with apply_bins and have no public home",
    # analytics functions and step types built on the engine
    "_utils.function_dispatch -> pipeline.steps._base": "decikit_function binds through Bindable, which has no public home",
    "_utils.function_dispatch -> pipeline.steps._function": "decikit_function binds through FunctionStep, which has no public home",
    "analytics._managers -> pipeline._engine.ir.decls": "nullable has no public home",
    "analytics._managers -> pipeline._engine.params": "InputRef and ParamSpec have no public home",
    "analytics._managers -> pipeline.steps._base": "Bindable and DataclassStep have no public home",
    "analytics.tables._encode -> pipeline._engine.params.tables": "rows_like has no public home",
    "analytics.tables.step -> pipeline.steps._values": "TableRef and TableValue have no public home",
    "analytics.trees._encode -> pipeline._engine.compile.outputs": "lookup has no public home",
    "analytics.trees._encode -> pipeline.steps.expr._postfix": "the tree encoder compiles expression features to postfix rows",
    "analytics.trees._walker -> pipeline.steps.expr._postfix": "the tree walker evaluates expression features with the postfix kernel",
    "lab.diff._smt -> analytics.tables._encode": "the prover reads a table's encoded variables, which have no public home",
    "lab.diff._smt -> analytics.trees._encode": "the prover reads a tree's feature kinds, which have no public home",
    # the resolved plan, param merging and flow imports
    "lab._describe -> pipeline._engine.wiring": "describe reads data edges off the resolved plan, which is internal",
    "lab._describe -> pipeline._engine.wiring.resolve": "describe reads data edges off the resolved plan, which is internal",
    "lab.checks._base -> pipeline._engine.wiring.resolve": "ctx.plan is the resolved plan, which is internal",
    "lab.checks._builtin.structure -> pipeline._engine.wiring.plan": "the structure checks walk the resolved plan, which is internal",
    "lab.experiments._cost -> pipeline._engine.wiring.resolve": "the cost estimate counts the resolved plan's calls, which is internal",
    "lab.testing._corpus -> pipeline._engine.wiring.resolve": "resolve is internal",
    "lab.diff._hash -> pipeline._engine.compile.fingerprint": "fingerprint has no public home",
    "lab.diff._worker -> pipeline.steps._entry": "import_flow has no public home",
    "lab.experiments._experiments -> pipeline.steps._entry": "import_flow has no public home",
    "lab.experiments._runner -> pipeline._engine.params": "param merge has no public home",
    "lab.experiments._runner -> pipeline._engine.run.state": "batch state and dtype mapping are internal",
    "lab.experiments._runner -> pipeline._engine.types": "cast_values and raw_values have no public home",
    "lab.experiments._runner -> pipeline._engine.wiring.plan": "walks the resolved plan, which is internal",
    "lab.experiments._runner -> pipeline.steps._entry": "import_flow has no public home",
    "lab.experiments._worker -> pipeline.steps._entry": "import_flow has no public home",
    # tooling over lab and engine internals
    "_tooling.bridge.bridge -> pipeline._engine.debug": "EVENT, the events' JSON adapter, is internal to the bridge protocol",
    "_tooling.bridge.bridge -> pipeline._engine.debug.edit": "hot-edit swap is internal to the bridge",
    "_tooling.bridge.bridge -> pipeline._engine.params": "param merge has no public home",
    "_tooling.bridge.building -> pipeline._engine.params": "param merge has no public home",
    "_tooling.bridge.forks -> pipeline._engine.params": "param merge and document keys have no public home",
    "_tooling.bridge.experiment -> lab.experiments._runner._load": "loads a definition's flow and input for the bridge's own run",
    "_tooling.bridge.experiment -> lab.experiments._runner._run": "runs with the bridge's own job handle over a live step",
    "_tooling.bridge.experiment -> pipeline.steps._entry": "import_flow has no public home",
    "_tooling.bridge.lineage -> pipeline._engine.wiring.plan": "lineage walks the resolved plan, which is internal",
    "_tooling.bridge.protocol -> lab._input": "InputFingerprint has no public home",
    "_tooling.bridge.rows -> lab._load": "read and LoadedData have no public home",
    "_tooling.bridge.run -> pipeline._engine.run.runners.interpreted": "the bridge drives the interpreted runner directly",
    "_tooling.cli -> pipeline._engine.compile": "cpu_target has no public home",
    "_tooling.cli._check -> pipeline.steps._entry": "import_flow has no public home",
    "_tooling.cli._diff -> lab._load": "read has no public home",
    "_tooling.cli.ids -> pipeline.steps.flowfile._schema": "the ids command needs the flow-file node names, which have no public home",
    "_tooling.mcp._tools -> lab._load": "read has no public home",
    "_tooling.serving._handler -> pipeline._engine.run.zones": "row_steps_only has no public home",
    "_tooling.serving._parse -> pipeline._engine.run.zones": "request parsing applies the engine's time-zone rules, which have no public home",
}

UPWARD_IMPORT: dict[str, str] = {  # {"importer module -> imported module": reason}
    "_utils.function_dispatch -> pipeline.steps._base": "analytics functions bind as steps; the dispatcher sits in _utils, below pipeline",
    "_utils.function_dispatch -> pipeline.steps._function": "analytics functions bind as steps; the dispatcher sits in _utils, below pipeline",
    "pipeline -> analytics.scoring": "decikit.pipeline exports ScorecardConfig, loaded on first use",
    "pipeline -> analytics.tables.step": "decikit.pipeline exports DecisionTableConfig, loaded on first use",
    "pipeline -> analytics.trees.step": "decikit.pipeline exports TreeConfig, loaded on first use",
    "pipeline.steps.flowfile._load -> analytics.trees": "a flow file's expression condition becomes a one-output tree",
}

LAYER_CYCLE: dict[str, str] = {}  # {"package -> package": reason}

SHARED_STATE: dict[str, str] = {  # {"path::Class.method": reason}
    "pipeline/_engine/run/engine.py::Executable._params": "writes a threading.local, so the report is per thread",
}

KERNEL_DECORATOR: dict[str, str] = {  # {path relative to decikit/: reason}
    "pipeline/_engine/compile/kernel.py": "the fused kernel body is an intrinsic built per process; fused kernels are never disk-cached",
    "analytics/binning/_kernels.py": "_points is reached from the row functions' globals, so their cache key covers its code",
    "analytics/tables/_matcher.py": "match's cache is keyed by every file of analytics/tables, analytics/trees and pipeline/steps/expr",
    "analytics/trees/_walker.py": "walk's and match's caches are keyed by every file of analytics/trees",
}


STEP_MODULE: dict[str, str] = {  # {"path relative to decikit/::Class": reason}
    "analytics/tables/step.py::DecisionTableConfig": "public module from before the _<name>_step.py rule; rename pending",
    "analytics/trees/step.py::TreeConfig": "public module from before the _<name>_step.py rule; rename pending",
}

NAMESPACE_PRIVATE_IMPORT: dict[str, str] = {  # {"importer module -> imported module.name": reason}
    "analytics.scoring._apply_scorecard -> analytics.binning._apply_bins._index_expr":
        "apply_scorecard needs bin indexes with no missing fallback and a known dtype, which apply_bins does not take",
    "analytics.metrics._iv_table -> analytics.binning._apply_bins._feature_series":
        "iv_table bins one unnamed series with one FeatureBins; apply_bins takes a table and a Bins",
    "analytics.metrics._psi_table -> analytics.binning._apply_bins._feature_series":
        "psi_table bins one unnamed series with one FeatureBins; apply_bins takes a table and a Bins",
    "analytics.tables._encode -> analytics.trees._encode": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._encode -> analytics.trees._ops": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._impl -> analytics.trees._encode": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._impl -> analytics.trees._walker": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._matcher -> analytics.trees._walker": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._matcher -> analytics.trees._walker._compare": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._matcher -> analytics.trees._walker._kind": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._matcher -> analytics.trees._walker._matches": "decision tables reuse the tree encoder and walker, which have no public home",
    "analytics.tables._reference -> analytics.trees._walker": "decision tables reuse the tree encoder and walker, which have no public home",
}
