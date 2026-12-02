# Handover: VS Code Variables & Params views

**Status:** implemented, uncommitted in the working tree. Awaiting review — not yet tested in a live VS Code debug session (see [Reviewer checklist](#reviewer-checklist)).
**Date:** 2026-12-01
**Area:** VS Code extension (`ui/vscode`), shared flow UI (`ui/lib`), debug bridge (`decikit/_tooling/bridge`).

## What this adds, in one paragraph

Selecting a node in the flow shows what it reads and writes. This change adds the missing **flow-global** views in the `decikit` activity-bar container — **Variables** (every pipeline column and the steps that read/write it; static, no debug session needed), **Values (debug)** (each column's current value and write timeline, populated only while a debug run is paused), and **Params** (what params the run loads, grouped by flow). It is per-record and statically driven from the flow IR, enriched at debug time. History depth is configurable. The right-hand inspector's now-duplicated static Reads/Writes sections were removed. Crucially, the live values are read **without** starting the long-lived `Bridge` server — a stateless observer reads the paused runner frame — so the existing native `debugpy` launch (breakpoints and stepping into step code) is unchanged.

Navigation and values are deliberately **separate views**: navigation is pure IR and always shows the full column list, while values depend on a live pause. Splitting them means a failed observation can no longer hide the navigation, and each view does one job. Right-clicking a column or a step offers **Go to code** and **Go to tree**; a plain click opens the code.

## Why it is shaped this way (read before reviewing)

Prior discussion established these constraints; they drive every design choice:

1. **Two domains, both flow-global, not frame-local.** *Variables* = pipeline columns (per-record data, `inputs`/`outputs`). *Params* = module config. Neither is the VS Code built-in Variables panel (Python locals), so they get their own views.
2. **Left sidebar, native tree views.** Using tree views (not a webview) gives VS Code's own collapse and the native filter box for free — no custom search UI.
3. **Static first, runtime second.** The `Variables` view populates from the flow IR alone (no session needed). During debugging it is enriched with values/history. Static "reads/writes per column" is a pure IR projection (`variableIndex`), independent of any run.
4. **No new debugger.** An earlier attempt to drive a long-lived `Bridge` session was buggy. This change deliberately reads a **paused Python frame** instead: the running interpreted runner keeps `state` (a `State` holding every `NodeVersion`) and the current node as live locals, so a stateless `observe()` can reconstruct per-column state. This is the same frame-walking trick `node_path()` already uses. The plain `debugpy` launch in `debugFlow` is untouched apart from adding `--row`.
5. **Per record only.** Batch/sweep is out of scope; the debug run slices the data to one record (`decikit.debug.record`, default 0).
6. **"Set" = has a produced value.** A column is "set" once a version that writes it has run for the record; before that it is nonexistent (shown with a `circle-slash`, and hidden from the variable list by default while debugging).

## Files

### New

| File | Lines | Purpose |
|---|---|---|
| `decikit/_tooling/bridge/observer.py` | 89 | Stateless `snapshot(state, row, depth, ...)` → per-column dict; `observe(row, depth)` walks up to the runner frame and returns that as JSON. |
| `tests/_tooling/bridge/test_observer.py` | 85 | Unit tests for `snapshot` (set/unset, value, writer, history, depth) and `observe` outside a frame. |
| `ui/lib/src/model/variables.ts` | 45 | `variableIndex(ir)` → per-column reads/writes/steps, in flow order. Pure, no runtime. |
| `ui/lib/test/variables.test.ts` | 61 | Tests for `variableIndex` (r/w/rw roles, input-only columns, ordering, dedupe, nesting). |
| `ui/vscode/src/observe.ts` | 50 | `Observe`/`ObserveColumn` types; `observeFrame()` evaluates the Python observer in the paused frame and returns `{ observe }` or `{ error }`; `findColumn()`. |
| `ui/vscode/src/variablesView.ts` | 68 | `VariablesProvider` tree: columns → read/write steps. Static navigation only, no runtime. |
| `ui/vscode/src/valuesView.ts` | 124 | `ValuesProvider` tree: columns → history children, live value + last writer, "show unset" filter, and a diagnostic node when an observation fails. |
| `ui/vscode/src/paramsView.ts` | 79 | `ParamsProvider` tree: params grouped by flow, current value, used-by jump. |

### Changed

| File | Change |
|---|---|
| `ui/lib/src/index.ts` | `export * from "./model/variables";` |
| `ui/lib/src/Inspector.tsx` | Removed the static `Reads`/`Writes` `<Section>`s from `NodeBody` (now duplicated by the Variables view). |
| `ui/vscode/package.json` | Added `decikit.variables`/`decikit.values`/`decikit.params` views; `decikit.revealStepByPath`, `decikit.variables.goToCode`/`goToTree`, `decikit.values.showUnset`/`hideUnset`/`filter` commands; the filter title buttons; settings `decikit.debug.record`, `decikit.variables.historyDepth`. |
| `ui/vscode/src/debugging.ts` | `DebugHooks.paused` now takes the `DebugStackFrame`; `debugFlow` always passes `--row <debug.record>`. |
| `ui/vscode/src/extension.ts` | Instantiates all three providers + tree views; wires `setDescribe` in `render()`; on each pause runs `observeFrame` → `values.setRuntime`; registers the navigation and filter commands. |

Net: eight new files (extension side grows by the Values view).

## How it flows

### Static (no debug session)

```
show flow → describe() → render()
  → variables.setDescribe(describe.ir)   // variableIndex(ir): names + r/w steps
  → values.setDescribe(describe.ir)      // same index, used to shape the value tree
  → params.setDescribe(describe)         // params schema + describe.values
```

The Variables tree lists every column mentioned in `inputs`/`outputs`, always (it never depends on a debug session). A column's children are its steps, each badged `r` / `w` / `r,w`. A plain click opens the step's code; right-clicking a column or step offers **Go to code** and **Go to tree** (`decikit.variables.goToCode` / `goToTree`). Params groups by the flow holding each step; a param with `used_by` jumps to its first reader.

### Runtime (debugging)

```
debugpy launch (bridge.run ... --row N)
  → native pause inside a step function
  → watchDebugger onStack → hooks.paused(path, frame)
  → extension: observeFrame(frame.session, frame.frameId, historyDepth)
       evaluates  __import__('decikit._tooling.bridge.observer', ...).observe(row=0, depth=D)
       in the paused frame (context "watch", falls back to "repl")
  → observer.observe walks sys._getframe up to InterpretedRunner._call / _frame,
    reads the live `state`, returns JSON of every column
  → values.setRuntime(observe)  // Values view refreshes: values, "last:", history
```

On continue/terminate, `hooks.paused(undefined)` clears runtime. While a runtime is present, columns with `set === false` are hidden unless the filter button is toggled. If every evaluate attempt fails, `observeFrame` returns `{ error }` and the Values view shows a **Could not read values** node with the first line of the error (hover for the full message) rather than silently going blank — the navigation view is unaffected. The observer path has been verified end-to-end under a real `debugpy` pause (a minimal DAP client attached to a breakpoint in a step returned the full column JSON with input values set and produced columns `set=false`).

## Behaviour and defaults

- **History depth:** `decikit.variables.historyDepth` (default 20). Passed to `observer.observe(depth=…)`.
- **Record:** `decikit.debug.record` (default 0). The debug launch passes `--row N`, so the run holds one record and the observer always reads `row=0`.
- **Variables (navigation):** column description → `N writers · M readers`; children are the read/write steps.
- **Values (debug):** column description → formatted value (+ `· last: <step>`); not set → `not set` with a `circle-slash`; children are the history entries (`<step>: <value>`, by `history` icon).
- **New commands:** `decikit.revealStepByPath` (internal, hidden from palette), `decikit.variables.goToCode`/`goToTree` (context menu), `decikit.values.showUnset`/`hideUnset` (title buttons, `$(eye)`/`$(eye-closed)`), `decikit.variables.filter`/`decikit.values.filter` (title buttons, `$(search)`).

## Verification performed

| Check | Result |
|---|---|
| `ui/vscode` `tsc -p tsconfig.json --noEmit` | clean |
| `ui/vscode` `vitest run` | 49/49 |
| `ui/lib` `vitest run` | 52/52 |
| `uv run pytest tests/_tooling/bridge/test_observer.py tests/lab/debug` | 92 passed |
| `vite build` (extension) + `vite build --config vite.webview.config.ts` | both succeed |
| Manual: `observe()` called **inside a step function** | returns correct node; current column `set=false` mid-run, inputs set |
| Real `debugpy` DAP pause, `evaluate` with `context: "watch"` and `"repl"` | `observe()` returns full JSON; input columns `set=true` with values, produced columns `set=false`; TS parse chain yields parsed columns |

The DAP check is the key live-path proof: a minimal client attaches to a real `debugpy` process stopped at a breakpoint inside a step, then evaluates the observer exactly as `observeFrame` does. Both `watch` and `repl` contexts return the data, so `justMyCode` does not filter it.

## Reviewer checklist

Please focus on these, roughly in order of risk:

1. **Live debug smoke test (highest value).** Start a real "Debug flow", step into a step function, and confirm the **Values (debug)** view fills with values and the timeline (the **Variables** navigation view is static and fills as soon as the flow is described). A minimal-DAP check already confirmed `observe()` returns data under `debugpy` in both `watch` and `repl` contexts; the remaining manual step is confirming the VS Code tree populates. If an evaluate fails, the Values view now shows **Could not read values** with the error rather than going blank.
2. **`observer.py` correctness.** Confirm `writtenBy`/`changedBy` semantics match intent (mirrors `Bridge.state` / `lineage.attribution`), and that unset columns are reported `set=false` rather than omitted. Note the documented limitation: **loop carried values appear once in history, not per-iteration** (a `NodeVersion` is reused across iterations).
3. **Removing Reads/Writes from the inspector** (`Inspector.tsx`). Confirm no other code depended on those sections and that `ValueBody`/`Chips` (still used elsewhere) are intact. This is a UX decision: flow-global info moved to the left, the right stays node detail.
4. **`--row` always applied.** `debugFlow` now slices to one record for every debug run. Confirm that is acceptable for reviewers who previously debugged whole batches. (This is the "per record only" decision; if batch debugging must remain, gate `--row` behind the setting being explicitly set.)
5. **Async pause handler.** `extension.ts` fires `observeFrame(...).then(setRuntime)` without awaiting; confirm no races with rapid stepping (a stale observe could land after a newer pause — acceptable since it self-corrects on the next pause, but worth a look).
6. **Package contributions.** JSON valid, command ids unique, `view/title` menu uses the right `when`, no duplicate view ids.
7. **Style conventions.** No stray comments; docstring-only notes; matches surrounding code.

## Reuse and navigation (round 2)

Two issues were found testing against a real flow (`rccam`):

1. **Repeated steps in loops/subflows.** A column reported "6 writers · 18 readers" when the same three functions were just instantiated six times (`price_term` expanded inside `evaluate`, `block_bound`, `winner`, `own_offer`). `variableIndex` now de-duplicates touches by the step's `source` (its function identity) rather than by its expanded IR path, keeping one `ColumnTouch` per distinct step with a `count` of how many places it appears. The tree shows `r ×6` in the description. The index test covers this; `acc_n_minus_1` now shows 1 writer (`rate_factors ×6`) and 2 readers (`instalment ×12`, `naedo_capital ×6`).
2. **Go to code / tree did nothing.** For a YAML flow the Structure tree is built from the shallow YAML outline, but the Variables/Values views carry deep IR paths. A YAML outline omits the IR's shell groups (a loop's `body`, a branch's `arm0`) and does not expand components, so `structure.find(irPath)` missed and both commands silently no-op'd. `outline.ts` gains `stripShell` (drops `body`/`armN`) and `closestItem` (exact item, else the deepest outline ancestor); `StructureProvider.locate` uses it. `goToTree`/`revealStepByPath` reveal the closest item and post a graph selection. `revealNode` now finds the IR step via `irCall` (same `stripShell` normalisation) and opens its Python directly, so "go to code" lands on the function even when the step is only shown as an ancestor in the tree. Unit tests cover `stripShell`/`closestItem`; verify the live YAML case manually (it needs a real flow file).

## Known limitations / follow-ups (not blockers)

- **Params are display-only.** Mid-run editing/adjustment is intentionally out of scope; would need a round-trip to `Session.set` via the (currently unused for this) bridge.
- **Loop history granularity.** Carried values recorded once, not per iteration (documented in `observer.py`).
- **`observeFrame` failure is now visible, but coarse.** Both contexts failing shows a single diagnostic node; it does not distinguish "not paused in a runner frame" from "decikit not importable". Good enough to tell the view is live and why it is empty.
- **Not committed.** Everything is in the working tree; `docs/architecture/editor-bridge.md` and `docs/design_decisions/decisions/debugger-and-editors.md` should be updated to mention `observer.py` and the three views once this lands.

## How to run the checks

```bash
# Python
uv run pytest tests/_tooling/bridge/test_observer.py tests/lab/debug -q

# UI library (must build first so the extension resolves the new export)
cd ui && pnpm --filter @decikit/ui build
cd ui/lib && ../../ui/vscode/node_modules/.bin/vitest run
cd ui/lib && ../../ui/vscode/node_modules/.bin/tsc -p tsconfig.build.json --noEmit

# Extension
cd ui/vscode && node_modules/.bin/tsc -p tsconfig.json --noEmit
cd ui/vscode && node_modules/.bin/vitest run
cd ui/vscode && node_modules/.bin/vite build
cd ui/vscode && node_modules/.bin/vite build --config vite.webview.config.ts
```
