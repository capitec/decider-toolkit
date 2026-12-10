import textwrap

from decikit._tooling.mcp import _tools as tools


def _project(root, name):
    (root / name).mkdir()
    (root / name / "pipeline.py").write_text(textwrap.dedent(f'''
        from decikit.pipeline import flow

        def step_{name}(x: float) -> float:
            return x + 1.0

        def build():
            return flow(step_{name}, name="{name}")
    '''))


def test_projects_with_the_same_file_name_each_resolve_to_their_own_flow(tmp_path):
    _project(tmp_path, "alpha")
    _project(tmp_path, "beta")
    flows = tools.discover_flows(str(tmp_path))["flows"]
    assert len({f["entry"] for f in flows}) == 2
    for f in flows:
        assert tools.describe_flow(f["entry"])["flow"]["name"] == f["file"].split("/")[-2]


def test_a_plain_file_entry_checks_a_params_document(tmp_path):
    from decikit._tooling.mcp import _params

    (tmp_path / "pipeline.py").write_text(textwrap.dedent('''
        from decikit.pipeline import flow, param, step

        def clip(x: float, cap: float = param(10.0)) -> float:
            return min(x, cap)

        pipeline = flow(step(clip, output="y"), name="p")
    '''))
    params = tmp_path / "configs" / "0.0.0" / "params.json"
    params.parent.mkdir(parents=True)
    params.write_text("{}")
    [found] = tools.discover_flows(str(tmp_path))["flows"]
    reply = _params.params_view(str(params), found["entry"])
    assert reply.get("saved") is not False, reply
    assert "cap" in str(reply["schema"])
