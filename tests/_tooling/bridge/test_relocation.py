import importlib.util
import subprocess
import sys


def test_the_bridge_is_a_submodule_of_decikit_with_no_separate_distribution():
    assert importlib.util.find_spec("decikit._tooling.bridge") is not None
    assert importlib.util.find_spec("decikit_bridge") is None


def test_the_tooling_lives_under_one_private_package():
    for old in ("decikit.cli", "decikit.mcp", "decikit.bridge", "decikit._bridge", "decikit._tools"):
        assert importlib.util.find_spec(old) is None, old


def test_the_bridge_exposes_its_transport_helpers_under_decikit():
    from decikit._tooling.bridge.bridge import Bridge, main
    from decikit._tooling.bridge.loading import load_module
    from decikit._tooling.bridge.runs import tree_path
    from decikit._tooling.bridge.timeline import Timeline

    assert all(callable(x) for x in (Bridge, main, load_module, tree_path, Timeline))


def test_the_launch_entry_point_is_python_m_decikit_tooling_bridge():
    assert importlib.util.find_spec("decikit._tooling.bridge.__main__") is not None


def test_python_m_decikit_tooling_bridge_answers_on_stdio():
    out = subprocess.run([sys.executable, "-m", "decikit._tooling.bridge"], input='{"id": 1, "cmd": "hello"}\n{"id": 2, "cmd": "exit"}\n',
                         capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    assert '"id": 1, "ok": true' in out.stdout
