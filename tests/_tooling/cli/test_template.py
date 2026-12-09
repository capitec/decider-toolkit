import os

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
