import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { expect, it, vi } from "vitest";

vi.mock("vscode", () => {
  const qp = () => {
    const q: any = {
      items: [], selectedItems: [], value: "", dispose() {}, onDidHide() {},
      onDidAccept(f: () => void) { q.accept = f; },
      show() { queueMicrotask(() => { q.selectedItems = [{ label: "step_a", value: "step_a" }]; q.accept(); }); },
    };
    return q;
  };
  return {
    window: {
      showQuickPick: async (items: any[]) => items.find((i) => i.value === ""),
      showInputBox: async (o: any) => (o.validateInput("shared") ? undefined : "shared"),
      createQuickPick: qp,
    },
    ThemeIcon: class {},
    ThemeColor: class {},
  };
});

it.each([
  ["shared", "yaml"], ["shared", "yml"], ["shared", "json"], ["Shared", "yaml"],
])("a new subflow named like an existing %s.%s file is refused and the file kept", async (stem, ext) => {
  const { promptNode } = await import("../src/insert");
  const project = fs.mkdtempSync(path.join(os.tmpdir(), "insert-"));
  fs.mkdirSync(path.join(project, "flows"));
  const file = path.join(project, "flows", `${stem}.${ext}`);
  fs.writeFileSync(file, "keep me");
  const node = await promptNode("subflow", path.join(project, "flow.yaml"), async () => ["step_a"]);
  expect(node).toBeUndefined();
  expect(fs.readFileSync(file, "utf8")).toBe("keep me");
  expect(fs.readdirSync(path.join(project, "flows"))).toEqual([`${stem}.${ext}`]);
  fs.rmSync(project, { recursive: true });
});
