import * as vscode from "vscode";
import { lastSegment, variableIndex, type ColumnIndexEntry, type ColumnRole, type ColumnTouch, type IRNodeJson } from "@decikit/ui";

export type VarItem = { kind: "column"; entry: ColumnIndexEntry } | { kind: "touch"; name: string; touch: ColumnTouch };

const badge = (role: ColumnRole) => (role === "rw" ? "r,w" : role);
const COLUMN = new vscode.ThemeIcon("symbol-variable");

/** The step path a Variables or Values item points at: a step, its last writer, or a history producer. */
export function itemPath(item: {
  kind: string;
  entry?: ColumnIndexEntry;
  touch?: ColumnTouch;
  step?: string;
}): string | undefined {
  if (item.touch) return item.touch.path;
  if (item.kind === "history") return item.step && item.step !== "input" ? item.step : undefined;
  if (item.entry) return item.entry.writes[item.entry.writes.length - 1]?.path;
  return undefined;
}

/** The Variables view: the shown flow's columns and the steps that read/write them. Static, no debug session needed. */
export class VariablesProvider implements vscode.TreeDataProvider<VarItem> {
  private changed = new vscode.EventEmitter<void>();
  readonly onDidChangeTreeData = this.changed.event;
  private entries: ColumnIndexEntry[] = [];
  filter = "";

  setDescribe(ir: IRNodeJson | undefined) {
    this.entries = ir ? variableIndex(ir) : [];
    this.changed.fire();
  }

  setFilter(text: string) {
    this.filter = text.trim().toLowerCase();
    this.changed.fire();
  }

  getTreeItem(item: VarItem): vscode.TreeItem {
    if (item.kind === "column") {
      const { entry } = item;
      const t = new vscode.TreeItem(entry.name, vscode.TreeItemCollapsibleState.Collapsed);
      t.id = `col:${entry.name}`;
      t.iconPath = COLUMN;
      t.description = `${entry.writes.length} writers · ${entry.reads.length} readers`;
      const at = entry.writes[entry.writes.length - 1]?.path;
      if (at) {
        t.contextValue = "varstep";
        t.command = { command: "decikit.variables.goToCode", title: "Go to code", arguments: [at] };
      }
      t.tooltip = at ? `${entry.name}\nlast written by ${at}` : entry.name;
      return t;
    }
    const t = new vscode.TreeItem(lastSegment(item.touch.path));
    t.id = `${item.name}#touch:${item.touch.path}`;
    const reused = item.touch.count > 1 ? ` · ×${item.touch.count}` : "";
    t.description = `${badge(item.touch.role)}${reused}`;
    t.tooltip = `${item.touch.path} (${item.touch.role === "r" ? "reads" : item.touch.role === "w" ? "writes" : "reads and writes"})${reused ? `\nused in ${item.touch.count} places` : ""}`;
    t.contextValue = "varstep";
    t.command = { command: "decikit.variables.goToCode", title: "Go to code", arguments: [item.touch.path] };
    return t;
  }

  getChildren(item?: VarItem): VarItem[] {
    if (!item) return this.entries.filter((e) => e.name.toLowerCase().includes(this.filter)).map((entry) => ({ kind: "column", entry }));
    if (item.kind !== "column") return [];
    return item.entry.steps.map((touch) => ({ kind: "touch", name: item.entry.name, touch }));
  }
}
