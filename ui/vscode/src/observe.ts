import * as vscode from "vscode";
import { fromRepr } from "./locate";

/** One pipeline column as the observer sees it in a paused frame. */
export interface ObserveColumn {
  name: string;
  set: boolean;
  value: unknown;
  writtenBy: string | null;
  changedBy: string | null;
  versions: number;
  dtype: string | null;
  history: Array<{ step: string; value: unknown }>;
}

/** The observer's record-wide state: which columns are set and their value timelines. */
export interface Observe {
  row: number;
  node: string | null;
  columns: ObserveColumn[];
}

/** An observation, or why the paused frame could not be read. */
export interface Observed {
  observe?: Observe;
  error?: string;
}

const EXPRESSION = (depth: number) => `__import__('decikit._tooling.bridge.observer', fromlist=['observe']).observe(row=0, depth=${depth})`;

/** Evaluate the Python observer in the paused frame; the error message when every attempt fails. */
export async function observeFrame(session: vscode.DebugSession, frameId: number, depth: number): Promise<Observed> {
  // "watch" runs in the frame; "repl" is a fallback for adapters that filter code called from a watch.
  let error: string | undefined;
  for (const context of ["watch", "repl"] as const) {
    try {
      const r = await session.customRequest("evaluate", { expression: EXPRESSION(depth), frameId, context });
      const json = fromRepr(r.result) ?? (typeof r.result === "string" ? r.result : undefined);
      const observe = json ? (JSON.parse(json) as Observe) : undefined;
      if (observe) return { observe };
    } catch (e) {
      error = (e as Error).message;
    }
  }
  return { error: error ?? "the observer returned nothing" };
}

export function findColumn(o: Observe | undefined, name: string): ObserveColumn | undefined {
  return o?.columns.find((c) => c.name === name);
}
