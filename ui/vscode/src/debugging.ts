import { promises as fs } from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import * as vscode from "vscode";
import { callNodes, type CallNodeJson, type IRNodeJson } from "@decikit/ui";
import { configuredExecutable } from "./python";
import { breakpointPaths, callsAt, fromRepr, NODE_PATH, onlyAt, pausedAt, type SourceLine } from "./locate";

const PYTHON_DEBUGGERS = new Set(["debugpy", "python"]);

export interface DebugHooks {
  /** The shown flow's described IR. */
  ir(): IRNodeJson | undefined;
  /** Show this flow, when a session for another one starts. */
  show(file: string, pipeline?: string): void;
  paused(path: string | undefined, frame?: vscode.DebugStackFrame): void;
  breakpoints(paths: Set<string>): void;
}

/** The rows of the last debug run, to run again in one pick. */
let lastRows: { label: string; file: string } | undefined;

type Pick = vscode.QuickPickItem & { run: () => Promise<string | undefined | null> };

/** Ask which rows to debug on: the file path, `undefined` for the flow's own sample, `null` if cancelled. */
async function chooseRows(file: string): Promise<string | undefined | null> {
  const items: Pick[] = [
    {
      label: "$(beaker) Sample",
      detail: "The module's SAMPLE, else sample_request.json in the project root (the run prints which)",
      run: async () => undefined,
    },
    {
      label: "$(file) Choose a file…",
      detail: "JSON, CSV or Parquet rows",
      run: async () => {
        const picked = await vscode.window.showOpenDialog({ filters: { Rows: ["json", "csv", "parquet"] }, defaultUri: vscode.Uri.file(path.dirname(file)) });
        return picked?.length ? remember(picked[0].fsPath, path.basename(picked[0].fsPath)) : null;
      },
    },
    {
      label: "$(clippy) Paste JSON from clipboard",
      detail: "A record or a list of records",
      run: async () => {
        const text = await vscode.env.clipboard.readText();
        try {
          JSON.parse(text);
        } catch {
          void vscode.window.showErrorMessage("The clipboard doesn't hold valid JSON.");
          return null;
        }
        const tmp = path.join(os.tmpdir(), `decikit-payload-${Date.now()}.json`);
        await fs.writeFile(tmp, text);
        return remember(tmp, "pasted JSON");
      },
    },
  ];
  if (lastRows) items.unshift({ label: `$(history) Run again: ${lastRows.label}`, detail: lastRows.file, run: async () => lastRows!.file });
  const choice = await vscode.window.showQuickPick(items, { placeHolder: "Rows to debug the flow on" });
  return choice ? choice.run() : null;
}

function remember(file: string, label: string): string {
  lastRows = { label, file };
  return file;
}

/** Run a pipeline to the end under debugpy, in plain Python, so breakpoints in its steps stop. `params` are merged over the flow's own. */
export async function debugFlow(file: string, pipeline?: string, choose = true, params?: object): Promise<void> {
  let rows: string | undefined;
  if (choose) {
    const picked = await chooseRows(file);
    if (picked === null) return;
    rows = picked;
  }
  const python = configuredExecutable(path.dirname(file));
  const row = vscode.workspace.getConfiguration("decikit").get<number>("debug.record", 0);
  await vscode.debug.startDebugging(vscode.workspace.getWorkspaceFolder(vscode.Uri.file(file)), {
    type: "debugpy",
    request: "launch",
    name: `decikit: ${pipeline ?? path.basename(file)}`,
    module: "decikit._tooling.bridge.run",
    args: [file, ...(pipeline ? ["--pipeline", pipeline] : []), ...(rows ? ["--data", rows] : []), "--row", String(row), ...(params && Object.keys(params).length ? ["--params", JSON.stringify(params)] : [])],
    cwd: path.dirname(file),
    justMyCode: true,
    console: "integratedTerminal",
    ...(python ? { python } : {}),
    decikitFlow: file,
    decikitPipeline: pipeline,
  });
}

/**
 * Mirror the Python debugger onto the flow: where it is paused, and which nodes
 * have breakpoints. `relocate` maps the current pause again, once a flow is described.
 */
export function watchDebugger(hooks: DebugHooks): { disposables: vscode.Disposable[]; relocate: () => void } {
  let asked = 0;
  const onStack = async (item: vscode.DebugThread | vscode.DebugStackFrame | undefined) => {
    const ask = ++asked;
    const ir = hooks.ir();
    if (!(item instanceof vscode.DebugStackFrame) || !PYTHON_DEBUGGERS.has(item.session.type) || !ir) return hooks.paused(undefined);
    const at = await locate(item, ir);
    if (ask === asked) hooks.paused(at, item);
  };
  const disposables = [
    vscode.debug.onDidStartDebugSession((s) => {
      if (s.configuration.decikitFlow) hooks.show(s.configuration.decikitFlow, s.configuration.decikitPipeline);
    }),
    vscode.debug.onDidChangeActiveStackItem(onStack),
    vscode.debug.registerDebugAdapterTrackerFactory("*", {
      createDebugAdapterTracker: (s) =>
        PYTHON_DEBUGGERS.has(s.type)
          ? { onWillReceiveMessage: (m) => void (["continue", "next", "stepIn", "stepOut"].includes(m.command) && hooks.paused(undefined)) }
          : undefined,
    }),
    vscode.debug.onDidTerminateDebugSession(() => hooks.paused(undefined)),
    vscode.debug.onDidChangeBreakpoints(() => {
      const ir = hooks.ir();
      if (ir) hooks.breakpoints(breakpointPaths(ir, sourceLines()));
    }),
  ];
  return { disposables, relocate: () => void onStack(vscode.debug.activeStackItem) };
}

/** Add a breakpoint at a step's first line, or remove the ones that stop there. In a reused function it stops at this node only. */
export function toggleBreakpoint(ir: IRNodeJson, nodePath: string) {
  const node = callNodes(ir).find((n) => n.path === nodePath);
  const py = node && userCode(node) ? node.python : undefined;
  if (!py) return;
  const existing = sourceBreakpoints().filter((bp) => breakpointPaths(ir, [lineOf(bp)]).has(nodePath));
  if (existing.length) return vscode.debug.removeBreakpoints(existing);
  const line = py.bodyLine ?? py.line;
  const shared = callsAt(ir, { file: py.file, line }).length > 1;
  const location = new vscode.Location(vscode.Uri.file(py.file), new vscode.Position(line - 1, 0));
  vscode.debug.addBreakpoints([new vscode.SourceBreakpoint(location, true, shared ? onlyAt(nodePath) : undefined)]);
}

/** Make the breakpoints match the graph's dots: toggle each node whose dot changed. */
export function setBreakpointNodes(ir: IRNodeJson, wanted: Set<string>) {
  const now = breakpointPaths(ir, sourceLines());
  for (const p of new Set([...now, ...wanted])) if (now.has(p) !== wanted.has(p)) toggleBreakpoint(ir, p);
}

export function currentBreakpoints(ir: IRNodeJson): Set<string> {
  return breakpointPaths(ir, sourceLines());
}

/** A step whose Python is the user's: a tree or table runs decikit's own walker, where `justMyCode` never stops. */
export function userCode(n: CallNodeJson): boolean {
  return !!n.python && n.callKind !== "row";
}

async function locate(item: vscode.DebugStackFrame, ir: IRNodeJson): Promise<string | undefined> {
  try {
    const r = await item.session.customRequest("evaluate", { expression: NODE_PATH, frameId: item.frameId, context: "watch" });
    const at = fromRepr(r.result);
    if (at) return at;
  } catch {
    // decikit not importable in the debuggee: fall back to where the frames are.
  }
  const { stackFrames } = await item.session.customRequest("stackTrace", { threadId: item.threadId, startFrame: 0, levels: 50 });
  const frames: { id: number; line: number; source?: { path?: string } }[] = stackFrames;
  const from = Math.max(0, frames.findIndex((f) => f.id === item.frameId));
  return pausedAt(ir, frames.slice(from).flatMap((f) => (f.source?.path ? [{ file: f.source.path, line: f.line }] : [])));
}

function sourceBreakpoints(): vscode.SourceBreakpoint[] {
  return vscode.debug.breakpoints.filter((b): b is vscode.SourceBreakpoint => b instanceof vscode.SourceBreakpoint);
}

function sourceLines(): SourceLine[] {
  return sourceBreakpoints().filter((b) => b.enabled).map(lineOf);
}

function lineOf(bp: vscode.SourceBreakpoint): SourceLine {
  return { file: bp.location.uri.fsPath, line: bp.location.range.start.line + 1, condition: bp.condition };
}
