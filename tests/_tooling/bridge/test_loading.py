import json
import sys

from decikit._tooling.bridge.loading import flow_components


def test_a_flow_files_components_import_from_a_src_layout_project(tmp_path, monkeypatch):
    package = tmp_path / "src" / "srclayout_demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "steps.py").write_text("def ratio(income: float, debt: float) -> float:\n    return debt / income\n")
    (tmp_path / "flows").mkdir()
    flow = tmp_path / "flows" / "credit.json"
    flow.write_text(json.dumps({"flow": "credit", "components": "srclayout_demo.steps", "steps": ["ratio"]}))
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        assert flow_components(flow).ratio(100.0, 25.0) == 0.25
    finally:
        for name in [m for m in sys.modules if m.split(".")[0] == "srclayout_demo"]:
            del sys.modules[name]
