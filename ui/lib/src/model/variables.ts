import { callNodes, type IRNodeJson } from "./protocol";

export type ColumnRole = "r" | "w" | "rw";

export interface ColumnTouch {
  path: string;
  role: ColumnRole;
  pos: number;
  /** How many instantiations of this step touch the column (a reused subflow appears once, with its count). */
  count: number;
}

export interface ColumnIndexEntry {
  name: string;
  /** Steps that read the column, in flow order, one per distinct step. */
  reads: ColumnTouch[];
  /** Steps that write the column, in flow order, one per distinct step. */
  writes: ColumnTouch[];
  /** Merged, de-duplicated by step, in flow order; a step that does both has role "rw". */
  steps: ColumnTouch[];
}

/** Every pipeline column the flow mentions, with the steps that read/write it, in flow order. Sorted by name. */
export function variableIndex(ir: IRNodeJson): ColumnIndexEntry[] {
  const entries = new Map<string, ColumnIndexEntry>();
  const touches = new Map<string, Map<string, ColumnTouch>>();

  callNodes(ir).forEach((node, pos) => {
    const reads = new Set(node.inputs ?? []);
    const writes = new Set(node.outputs ?? []);
    const names = new Set([...reads, ...writes]);
    // The same step definition reused by a subflow has one `source`; list it once per column, not once per path.
    const key = node.source || node.path;

    for (const name of names) {
      let entry = entries.get(name);
      let byKey = touches.get(name);
      if (!entry) {
        entry = { name, reads: [], writes: [], steps: [] };
        byKey = new Map();
        entries.set(name, entry);
        touches.set(name, byKey);
      }
      const readsIt = reads.has(name);
      const writesIt = writes.has(name);
      const present = byKey!.get(key);
      if (present) {
        present.count += 1;
        if (readsIt && writesIt) present.role = "rw";
      } else {
        const touch: ColumnTouch = { path: node.path, role: readsIt ? (writesIt ? "rw" : "r") : "w", pos, count: 1 };
        byKey!.set(key, touch);
        entry.steps.push(touch);
        if (readsIt) entry.reads.push(touch);
        if (writesIt) entry.writes.push(touch);
      }
    }
  });

  return [...entries.values()].sort((a, b) => a.name.localeCompare(b.name));
}
