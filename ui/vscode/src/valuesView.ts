import * as vscode from "vscode";
import { formatValue, lastSegment, variableIndex, type ColumnIndexEntry, type IRNodeJson } from "@decikit/ui";
import { findColumn, type Observe, type ObserveColumn } from "./observe";

export type ValItem =
  | { kind: "column"; entry: ColumnIndexEntry }
  | { kind: "history"; name: string; index: number; step: string; value: unknown; merged: boolean }
  | { kind: "empty" }
  | { kind: "error"; message: string }
  | { kind: "unset"; name: string };

const COLUMN = new vscode.ThemeIcon("symbol-variable");
const UNSET = new vscode.ThemeIcon("circle-slash");

/** The Values view: each column's current value and write timeline while a debug run is paused. */
export class ValuesProvider implements vscode.TreeDataProvider<ValItem> {
  private changed = new vscode.EventEmitter<void>();
  readonly onDidChangeTreeData = this.changed.event;
  private entries: ColumnIndexEntry[] = [];
  private runtime?: Observe;
  private error?: string;
  showUnset = false;
  filter = "";

  setDescribe(ir: IRNodeJson | undefined) {
    this.entries = ir ? variableIndex(ir) : [];
    this.changed.fire();
  }

  setRuntime(o?: Observe, error?: string) {
    this.runtime = o;
    this.error = error;
    this.changed.fire();
  }

  /** Whether a debug run is being observed. */
  get live() {
    return !!this.runtime || !!this.error;
  }

  setFilter(text: string) {
    this.filter = text.trim().toLowerCase();
    this.changed.fire();
  }

  toggleShowUnset() {
    this.showUnset = !this.showUnset;
    this.changed.fire();
  }

  getTreeItem(item: ValItem): vscode.TreeItem {
    if (item.kind === "empty") {
      const t = new vscode.TreeItem("No live values: pause in a step during a debug run.");
      t.id = "empty";
      t.iconPath = UNSET;
      return t;
    }
    if (item.kind === "error") {
      const t = new vscode.TreeItem("Could not read values");
      t.id = "error";
      t.iconPath = new vscode.ThemeIcon("warning");
      t.tooltip = item.message;
      t.description = item.message.split("\n")[0];
      return t;
    }
    if (item.kind === "unset") {
      const t = new vscode.TreeItem(item.name);
      t.id = `col:${item.name}`;
      t.iconPath = UNSET;
      t.description = "not set";
      return t;
    }
    if (item.kind === "column") {
      const { entry } = item;
      const col = findColumn(this.runtime, entry.name);
      const t = new vscode.TreeItem(entry.name, vscode.TreeItemCollapsibleState.Collapsed);
      t.id = `col:${entry.name}`;
      t.iconPath = COLUMN;
      const last = col?.writtenBy && col.writtenBy !== "input" ? ` · last: ${lastSegment(col.writtenBy)}` : "";
      t.description = `${formatValue(col?.value, entry.name)}${last}`;
      const at = col?.writtenBy && col.writtenBy !== "input" ? col.writtenBy : entry.writes[entry.writes.length - 1]?.path;
      if (at) {
        t.contextValue = "varstep";
        t.command = { command: "decikit.variables.goToCode", title: "Go to code", arguments: [at] };
      }
      t.tooltip = col
        ? `${entry.name} (${col.dtype})\nlast written by ${col.writtenBy}\nlast changed by ${col.changedBy}\n${col.versions} version${col.versions === 1 ? "" : "s"}`
        : entry.name;
      return t;
    }
    const source = item.step === "input" ? "input data" : `${lastSegment(item.step)}${item.merged ? " (branch/loop merge)" : ""}`;
    const t = new vscode.TreeItem(`${source}: ${formatValue(item.value, item.name)}`);
    t.id = `${item.name}#hist:${item.index}`;
    t.iconPath = new vscode.ThemeIcon("history");
    t.tooltip = `${item.step}\n${formatValue(item.value, item.name)}`;
    if (item.step !== "input") {
      t.contextValue = "varstep";
      t.command = { command: "decikit.variables.goToCode", title: "Go to code", arguments: [item.step] };
    }
    return t;
  }

  getChildren(item?: ValItem): ValItem[] {
    if (!item) {
      if (this.error) return [{ kind: "error", message: this.error }];
      if (!this.runtime) return [{ kind: "empty" }];
      return this.entries.filter((e) => this.visible(e)).map((entry) => ({ kind: "column", entry }));
    }
    if (item.kind !== "column") return [];
    const { entry } = item;
    const col: ObserveColumn | undefined = findColumn(this.runtime, entry.name);
    if (!col?.set) return [{ kind: "unset", name: entry.name }];
    const calls = new Set(entry.steps.map((t) => t.path));
    return col.history
      .map((h, index): ValItem => ({ kind: "history", name: entry.name, index, step: h.step, value: h.value, merged: h.step !== "input" && !calls.has(h.step) }))
      .reverse();
  }

  private visible(entry: ColumnIndexEntry): boolean {
    if (!entry.name.toLowerCase().includes(this.filter)) return false;
    if (this.showUnset) return true;
    return findColumn(this.runtime, entry.name)?.set === true;
  }
}
