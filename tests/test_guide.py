"""Every Python example in decikit/GUIDE.md runs, inside a project made by `decikit template credit_risk`."""
import os
import re
import sys
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

import decikit
import decikit.pipeline
from decikit._tooling.cli import cli

GUIDE = (Path(decikit.__file__).parent / "GUIDE.md").read_text()
BLOCKS = re.findall(r"```python\n(.*?)```", GUIDE, re.S)

# Examples of behaviour that lands with fixes outside the guide; un-xfail them once merged.
PENDING = {
}


def _marks(block: str):
    return [pytest.mark.xfail(reason=why, strict=False) for key, why in PENDING.items() if key in block]


@pytest.fixture
def credit_risk_project(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if not k.upper().startswith("DECIKIT_")})
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    for name in [m for m in sys.modules if m.split(".")[0] == "credit_risk"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.chdir(tmp_path)
    assert CliRunner().invoke(cli, ["template", "credit_risk"]).exit_code == 0
    monkeypatch.chdir(tmp_path / "credit_risk")


def test_the_guide_has_examples():
    assert len(BLOCKS) >= 6


@pytest.mark.parametrize("block", [pytest.param(b, marks=_marks(b), id=f"block{i}") for i, b in enumerate(BLOCKS)])
def test_guide_example_runs(block, credit_risk_project):
    exec(compile(block, "GUIDE.md", "exec"), {"__name__": "guide"})


def test_the_guide_runs_as_one_notebook(credit_risk_project):
    # Names pile up as in a notebook: a table called `price`, then a step that reads `items.price`.
    namespace = {"__name__": "guide"}
    for block in BLOCKS:
        exec(compile(block, "GUIDE.md", "exec"), namespace)


def test_the_package_docstring_quickstart_runs():
    quickstart = re.search(r"```python\n(.*?)```", decikit.pipeline.__doc__, re.S).group(1)
    exec(compile(textwrap.dedent(quickstart), "decikit.pipeline.__doc__", "exec"), {})


def test_decikit_guide_prints_the_guide():
    result = CliRunner().invoke(cli, ["guide"])
    assert result.exit_code == 0 and result.output.strip() == GUIDE.strip()
