import os
import subprocess
import sys

import pytest
from click.testing import CliRunner

from decikit._tooling.cli import cli


def _template(tmp_path, *args):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        result = CliRunner().invoke(cli, ["template", *args])
    finally:
        os.chdir(cwd)
    assert result.exit_code == 0, result.output


def test_default_directory_is_the_package(tmp_path):
    _template(tmp_path, "fraud_rules")
    assert "fraud_rules.pipeline:build" in (tmp_path / "fraud_rules" / ".env").read_text()


def test_package_takes_the_name_of_the_given_directory(tmp_path):
    _template(tmp_path, "fraud_rules", "scoring")
    project = tmp_path / "scoring"
    assert "scoring.pipeline:build" in (project / ".env").read_text()
    assert "from scoring.inference import Handler" in (project / "tests" / "test_pipeline.py").read_text()


def test_directory_name_is_made_a_valid_package_name(tmp_path):
    _template(tmp_path, "other", "fraud-rules")
    assert "fraud_rules.pipeline:build" in (tmp_path / "fraud-rules" / ".env").read_text()


def _decikit(project, *args):
    # -I: neither the cwd nor PYTHONPATH reaches sys.path, so only the project's own layout can make it importable.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DECIKIT_", "PYTHONPATH"))}
    return subprocess.run([sys.executable, "-I", "-c", "from decikit._tooling.cli import cli; cli()", *args],
                          cwd=project, env=env, capture_output=True, text=True)


def test_src_layout_puts_the_package_under_src(tmp_path):
    _template(tmp_path, "fraud_rules", "--src")
    project = tmp_path / "fraud_rules"
    assert (project / "src" / "fraud_rules" / "pipeline.py").is_file()
    inference = project / "src" / "fraud_rules" / "inference.py"
    assert "from decikit.serving import RequestHandler" in inference.read_text() and "_tooling" not in inference.read_text()
    assert not (project / "pipeline.py").exists() and not (project / "conftest.py").exists()
    for root_file in (".env", "pyproject.toml", "sample_request.json", "configs/0.0.0/params.json"):
        assert (project / root_file).is_file()
    assert 'name = "fraud_rules"' in (project / "pyproject.toml").read_text()


def test_flat_layout_has_no_pyproject(tmp_path):
    _template(tmp_path, "fraud_rules")
    assert not (tmp_path / "fraud_rules" / "pyproject.toml").exists()


@pytest.mark.parametrize("layout", [[], ["--src"]])
def test_build_and_the_generated_tests_pass_in_each_layout(tmp_path, layout):
    _template(tmp_path, "fraud_rules", *layout)
    project = tmp_path / "fraud_rules"
    built = _decikit(project, "build")
    assert built.returncode == 0, built.stderr
    assert "built config version 0.0.0" in built.stdout
    tests = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                           cwd=project, capture_output=True, text=True)
    assert tests.returncode == 0, tests.stdout + tests.stderr
