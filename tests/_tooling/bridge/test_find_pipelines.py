from __future__ import annotations

from decikit._tooling.bridge.describing import find_pipelines

SOURCE = '''
from decikit.pipeline import branch, flow, step

def is_big(x: float) -> bool:
    return x > 10.0

def _big(x: float) -> float:
    return 1.0

def _small(x: float) -> float:
    return 2.0

big = step(_big, name="y", output="y")
small = step(_small, name="y", output="y")
pipeline = flow(branch(is_big, big, small, modifies=["y"], name="by_size"), name="p")
'''


def test_steps_used_inside_a_branch_are_not_separate_candidates(tmp_path):
    import importlib.util

    file = tmp_path / "pipes_mod.py"
    file.write_text(SOURCE)
    spec = importlib.util.spec_from_file_location("pipes_mod", file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert [c["name"] for c in find_pipelines(mod, file)] == ["pipeline"]
