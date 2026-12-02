import { describe, expect, it } from "vitest";
import type { CallNodeJson, GroupNodeJson, IRNodeJson } from "../src/model/protocol";
import { variableIndex } from "../src/model/variables";

function call(path: string, inputs: string[], outputs: string[]): CallNodeJson {
  return { path, source: "", file: null, line: null, kind: "call", callKind: "scalar", inputs, outputs, params: {}, python: null, code: "c" };
}

function group(kind: GroupNodeJson["kind"], path: string, children: IRNodeJson[]): GroupNodeJson {
  return { path, source: "", file: null, line: null, kind, children };
}

describe("variable index", () => {
  // A pipeline input `amount`; `offer` written by sizing, then read later.
  const ir = group("sequence", "pipeline", [
    call("sizing/offer", ["amount"], ["offer"]),
    call("banding/fit", ["offer"], ["band"]),
    call("sizing/shrink", ["offer", "band"], ["offer"]),
  ]);

  it("a column written by one step and read by later steps", () => {
    const offer = variableIndex(ir).find((e) => e.name === "offer")!;
    expect(offer.writes.map((t) => t.path)).toEqual(["sizing/offer", "sizing/shrink"]);
    expect(offer.reads.map((t) => t.path)).toEqual(["banding/fit", "sizing/shrink"]);
    expect(offer.steps.map((t) => t.path)).toEqual(["sizing/offer", "banding/fit", "sizing/shrink"]);
  });

  it("a step that both reads and writes a column has role rw, once in steps", () => {
    const offer = variableIndex(ir).find((e) => e.name === "offer")!;
    const shrink = offer.steps.filter((t) => t.path === "sizing/shrink");
    expect(shrink).toEqual([{ path: "sizing/shrink", role: "rw", pos: 2, count: 1 }]);
    expect(offer.reads.find((t) => t.path === "sizing/shrink")!.role).toBe("rw");
    expect(offer.writes.find((t) => t.path === "sizing/shrink")!.role).toBe("rw");
  });

  it("the same step reused across subflows is listed once, with its count", () => {
    // The same function `instalment` instantiated in two subflows; it must appear once.
    const reused = group("sequence", "pipeline", [
      call("a/evaluate/instalment", ["acc"], ["acc_n"]),
      call("b/evaluate/instalment", ["acc"], ["acc_n"]),
    ]);
    reused.children[0] = { ...(reused.children[0] as CallNodeJson), source: "lib:instalment" };
    reused.children[1] = { ...(reused.children[1] as CallNodeJson), source: "lib:instalment" };
    const acc = variableIndex(reused).find((e) => e.name === "acc_n")!;
    expect(acc.writes.map((t) => t.path)).toEqual(["a/evaluate/instalment"]);
    expect(acc.writes[0].count).toBe(2);
    expect(acc.steps).toHaveLength(1);
  });

  it("a pipeline input column is read but never written", () => {
    const amount = variableIndex(ir).find((e) => e.name === "amount")!;
    expect(amount.writes).toEqual([]);
    expect(amount.reads.map((t) => t.path)).toEqual(["sizing/offer"]);
  });

  it("steps are de-duplicated by path and ordered by flow position", () => {
    const offer = variableIndex(ir).find((e) => e.name === "offer")!;
    const paths = offer.steps.map((t) => t.path);
    expect(paths).toEqual([...new Set(paths)]);
    expect(offer.steps.map((t) => t.pos)).toEqual([...offer.steps.map((t) => t.pos)].sort((a, b) => a - b));
  });

  it("sorting by name across multiple columns", () => {
    expect(variableIndex(ir).map((e) => e.name)).toEqual(["amount", "band", "offer"]);
  });

  it("nested group children are included", () => {
    const nested = group("sequence", "pipeline", [
      call("sizing/offer", ["amount"], ["offer"]),
      group("loop", "sizing/shrink", [call("sizing/shrink/too_big", ["offer"], ["too_big"]), call("sizing/shrink/step", ["offer"], ["offer"])]),
    ]);
    expect(variableIndex(nested).map((e) => e.name)).toEqual(["amount", "offer", "too_big"]);
    expect(variableIndex(nested).find((e) => e.name === "too_big")!.writes.map((t) => t.path)).toEqual(["sizing/shrink/too_big"]);
  });
});
