import * as vscode from "vscode";
import { formatValue, type DescribeResult, type ParamInfo } from "@decikit/ui";

export type ParamItem =
  | { kind: "group"; group: string; paths: string[] }
  | { kind: "param"; path: string; name: string; info: ParamInfo }
  | { kind: "row"; path: string; name: string; info: ParamInfo; index: number }
  | { kind: "cell"; path: string; name: string; info: ParamInfo; index: number; column: string };

type Row = Record<string, unknown>;

const OPEN_ALL = 20;
const GROUP = new vscode.ThemeIcon("symbol-namespace");
const PARAM = new vscode.ThemeIcon("symbol-parameter");

/** The Params view: what params are loaded for the run, grouped by the flow that holds their step. */
export class ParamsProvider implements vscode.TreeDataProvider<ParamItem> {
  private changed = new vscode.EventEmitter<void>();
  readonly onDidChangeTreeData = this.changed.event;
  private describe?: DescribeResult;
  private edits = new Map<string, unknown>();

  setDescribe(describe: DescribeResult | undefined) {
    this.describe = describe;
    this.changed.fire();
  }

  /** Session edits as the nested object the run merges over the flow's params. */
  overrides(): Record<string, unknown> {
    const out: Record<string, any> = {};
    for (const [key, value] of this.edits) {
      const [path, name] = key.split("|");
      const parts = [...path.split("/"), name];
      let at = out;
      for (const part of parts.slice(0, -1)) at = at[part] ??= {};
      at[parts[parts.length - 1]] = value;
    }
    return out;
  }

  reset() {
    this.edits.clear();
    this.changed.fire();
  }

  /** Ask for a new value; applies to the next debug run only. */
  async edit(item: ParamItem) {
    if (item.kind === "param" && !this.rows(item)) return this.editWhole(item);
    if (item.kind !== "cell") return;
    const rows = this.rows(item)!;
    const was = rows[item.index][item.column];
    const text = await vscode.window.showInputBox({
      title: `${item.name}[${item.index + 1}].${item.column} — applies to the next debug run`,
      value: JSON.stringify(was),
      validateInput: (t) => {
        const v = parse(t, { type: "json" } as ParamInfo);
        return v.error ?? (typeof v.value === typeof was ? undefined : `Expected ${typeof was}`);
      },
    });
    if (text === undefined) return;
    rows[item.index][item.column] = JSON.parse(text);
    this.setEdit(item, rows);
  }

  addRow(item: ParamItem) {
    if (item.kind !== "param") return;
    const rows = this.rows(item);
    if (!rows) return;
    const template = rows[rows.length - 1] ?? (item.info.default as Row[] | undefined)?.[0];
    if (!template) return void vscode.window.showErrorMessage("An empty table has no row to copy.");
    this.setEdit(item, [...rows, { ...template }]);
  }

  removeRow(item: ParamItem) {
    if (item.kind !== "row") return;
    this.setEdit(item, this.rows(item)!.filter((_, i) => i !== item.index));
  }

  private async editWhole(item: Extract<ParamItem, { kind: "param" }>) {
    const { info } = item;
    const current = this.currentValue(item.path, item.name, info);
    const text = await vscode.window.showInputBox({
      title: `${item.name} (${info.type}) — applies to the next debug run`,
      value: typeof current === "string" ? current : JSON.stringify(current),
      validateInput: (t) => (parse(t, info).error ?? boundsError(parse(t, info).value, info)),
    });
    if (text === undefined) return;
    this.setEdit(item, parse(text, info).value);
  }

  private setEdit(item: { path: string; name: string }, value: unknown) {
    this.edits.set(`${item.path}|${item.name}`, value);
    this.changed.fire();
  }

  /** A copy of the param's rows if it is a table, else undefined. */
  private rows(item: { path: string; name: string; info: ParamInfo }): Row[] | undefined {
    const v = this.currentValue(item.path, item.name, item.info);
    return Array.isArray(v) && v.every((r) => r && typeof r === "object" && !Array.isArray(r)) ? v.map((r) => ({ ...r })) : undefined;
  }

  getTreeItem(item: ParamItem): vscode.TreeItem {
    if (item.kind === "group") {
      const count = item.paths.reduce((n, p) => n + Object.keys(this.describe!.params[p]).length, 0);
      const open = count <= OPEN_ALL ? vscode.TreeItemCollapsibleState.Expanded : vscode.TreeItemCollapsibleState.Collapsed;
      const t = new vscode.TreeItem(item.group === "shared" ? "Shared" : item.group, open);
      t.id = `group:${item.group}`;
      t.iconPath = GROUP;
      t.description = `${count} params`;
      return t;
    }
    if (item.kind === "row") {
      const row = this.rows(item)![item.index];
      const t = new vscode.TreeItem(`row ${item.index + 1}`, vscode.TreeItemCollapsibleState.Collapsed);
      t.id = `row:${item.path}|${item.name}#${item.index}`;
      t.description = Object.entries(row).map(([k, v]) => `${k}=${v}`).join(", ");
      t.contextValue = "row";
      return t;
    }
    if (item.kind === "cell") {
      const t = new vscode.TreeItem(item.column);
      t.id = `cell:${item.path}|${item.name}#${item.index}.${item.column}`;
      t.description = String(this.rows(item)![item.index][item.column]);
      t.command = { command: "decikit.params.edit", title: "Edit value", arguments: [item] };
      return t;
    }
    const { info } = item;
    const rows = this.rows(item);
    if (rows) {
      const t = new vscode.TreeItem(item.name, vscode.TreeItemCollapsibleState.Collapsed);
      t.id = `param:${item.path}|${item.name}`;
      t.iconPath = PARAM;
      t.description = `table · ${rows.length} row${rows.length === 1 ? "" : "s"}${this.edits.has(`${item.path}|${item.name}`) ? " (edited)" : ""}`;
      t.contextValue = "table";
      return t;
    }
    const value = this.currentValue(item.path, item.name, info);
    const usedBy = (info.used_by as string[] | undefined) ?? [];
    const t = new vscode.TreeItem(item.name);
    t.id = `param:${item.path}|${item.name}`;
    t.iconPath = PARAM;
    const edited = this.edits.has(`${item.path}|${item.name}`);
    t.description = `${info.type} = ${formatValue(value, item.name)}${edited ? " (edited)" : ""}`;
    t.contextValue = "param";
    t.tooltip = [bounds(info), `used by ${usedBy.length} step${usedBy.length === 1 ? "" : "s"}`].filter(Boolean).join("\n");
    t.command = { command: "decikit.params.edit", title: "Edit value", arguments: [item] };
    return t;
  }

  getChildren(item?: ParamItem): ParamItem[] {
    if (!item) {
      if (!this.describe) return [];
      return groupParams(this.describe.params).map(([group, paths]) => ({ kind: "group", group, paths }));
    }
    if (item.kind === "row") return Object.keys(this.rows(item)![item.index]).map((column) => ({ ...item, kind: "cell" as const, column }));
    if (item.kind === "param") return (this.rows(item) ?? []).map((_, index) => ({ ...item, kind: "row" as const, index }));
    if (item.kind !== "group") return [];
    return item.paths.flatMap((path) =>
      Object.entries(this.describe!.params[path]).map(([name, info]) => ({ kind: "param" as const, path, name, info })),
    );
  }

  private currentValue(path: string, name: string, info: ParamInfo): unknown {
    let at: unknown = this.describe?.values;
    for (const part of [...path.split("/"), name]) at = at && typeof at === "object" ? (at as Record<string, unknown>)[part] : undefined;
    return this.edits.has(`${path}|${name}`) ? this.edits.get(`${path}|${name}`) : at === undefined ? info.default ?? null : at;
  }
}

function groupOf(path: string): string {
  return path === "shared" ? "shared" : path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
}

function groupParams(schema: Record<string, Record<string, ParamInfo>>): [string, string[]][] {
  const groups = new Map<string, string[]>();
  for (const path of Object.keys(schema)) {
    const group = groupOf(path);
    groups.set(group, [...(groups.get(group) ?? []), path]);
  }
  return [...groups].sort(([a], [b]) => (a === "shared" ? -1 : b === "shared" ? 1 : 0));
}

function bounds(info: ParamInfo): string {
  const parts = [info.ge !== undefined && `≥ ${info.ge}`, info.gt !== undefined && `> ${info.gt}`, info.le !== undefined && `≤ ${info.le}`, info.lt !== undefined && `< ${info.lt}`];
  return parts.filter(Boolean).join(", ");
}

function parse(text: string, info: ParamInfo): { value?: unknown; error?: string } {
  if (info.type === "str") return { value: text };
  try {
    return { value: JSON.parse(text) };
  } catch {
    return { error: `Not valid JSON for ${info.type}` };
  }
}

function boundsError(value: unknown, info: ParamInfo): string | undefined {
  if (typeof value !== "number") return undefined;
  const ok = (info.ge === undefined || value >= info.ge) && (info.gt === undefined || value > info.gt) && (info.le === undefined || value <= info.le) && (info.lt === undefined || value < info.lt);
  return ok ? undefined : `Must be ${bounds(info)}`;
}
