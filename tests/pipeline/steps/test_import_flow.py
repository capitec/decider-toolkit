import sys

from decikit.pipeline.steps._entry import import_flow


def test_import_flow_takes_its_tree_off_sys_path_even_when_the_module_changes_sys_path(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "path_inserting_flow.py").write_text("import sys\nsys.path.insert(0, 'added-by-module')\nflow = 42\n")
    try:
        assert import_flow("path_inserting_flow:flow", tmp_path) == 42
    finally:
        sys.modules.pop("path_inserting_flow", None)
    assert str(tmp_path) not in sys.path
    assert "added-by-module" in sys.path
