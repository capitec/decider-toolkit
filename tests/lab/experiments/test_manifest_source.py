import subprocess

import polars as pl
import pytest

from decikit.lab.experiments import Experiment
from decikit.pipeline.steps import flow, step


@step(output="y")
def dbl(x: float) -> float:
    return x * 2


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "a@b.c")
    git("config", "user.name", "a")
    (tmp_path / "flow.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-qm", "init")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _manifest():
    return Experiment("e", flow(dbl, name="p")).run(pl.DataFrame({"x": [1.0, 2.0]})).manifest


def test_clean_tree_is_reproducible(repo):
    manifest = _manifest()

    assert manifest.source.clean and manifest.reproducible


def test_dirty_tree_is_not_reproducible(repo):
    (repo / "flow.py").write_text("x = 2\n")

    manifest = _manifest()

    assert manifest.source.dirty_paths == ("flow.py",)
    assert manifest.revision.resolved is None
    assert not manifest.reproducible


def test_a_run_writing_into_the_repository_is_still_reproducible(repo):
    manifest = Experiment("e", flow(dbl, name="p")).run(pl.DataFrame({"x": [1.0]}), out_dir="results").manifest

    assert manifest.source.clean and manifest.reproducible
