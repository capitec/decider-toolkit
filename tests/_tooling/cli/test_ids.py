"""Durable id generation: byte-splice, safety gates, and evolution scenarios."""
import ast
import re
import subprocess
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from decikit.pipeline import _engine as engine
from decikit._tooling.cli import cli
from decikit.lab import describe
from decikit.pipeline._engine.ir.nodes import iter_nodes
from decikit._tooling.cli.ids import IdError, add_ids, generate
from decikit.pipeline.steps import flow, step

PIPELINE = '''"""A retail credit pipeline, kept readable."""
# keep this comment, the imports, the decorators and the spacing exactly.
from decikit.pipeline.steps import branch, dag, flow, step

@step(output="term_cap")  # a note on the decorator
def cap_by_income(term_cap: float) -> float:
    return term_cap


@step(output="x")
def other(x: float) -> float:
    return x


term = flow(
    cap_by_income,
    other,
    name="term",
)

p03 = dag(cap_by_income, other, name="p03")
by_sector = branch("on_card", cap_by_income, cap_by_income.named("pub"), modifies=["term_cap"], name="by_sector")
'''


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True).stdout


def _commit(repo: Path, message: str = "baseline") -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    return tmp_path


# ---- byte-splice (pure) -----------------------------------------------------

def test_add_ids_preserves_comments_and_formatting():
    text, changes = add_ids(PIPELINE)
    ast.parse(text)
    assert '# keep this comment' in text
    assert '"""A retail credit pipeline' in text
    assert '@step(output="term_cap", id=' in text  # existing decorator gains id, comment kept
    assert 'name="term",\n    id="' in text  # flow gains an id on its own line
    assert len(changes) == 5 and text.count('id="') == 5


def test_add_ids_inserts_correctly_after_non_ascii_text():
    src = ('@step(output="résumé")\ndef f(x: int) -> int:\n    return x\n\n'
           'p = flow(\n    f,\n    name="crédit",\n)\nq = flow(f, name="é")\n')
    text, changes = add_ids(src, lambda _d: "0123abcdef45")
    assert len(changes) == 3
    assert text == src.replace('"résumé")', '"résumé", id="0123abcdef45")').replace(
        'name="crédit",\n', 'name="crédit",\n    id="0123abcdef45",\n').replace(
        'name="é")', 'name="é", id="0123abcdef45")')


@pytest.mark.parametrize("src, expected", [
    ('@step(\n    output="a",  # why\n)\ndef f(): ...\n',
     '@step(\n    output="a",  # why\n    id="I",\n)\ndef f(): ...\n'),
    ('@step(\n    output="a"  # why\n)\ndef f(): ...\n',
     '@step(\n    output="a",  # why\n    id="I",\n)\ndef f(): ...\n'),
    ('p = flow(\n    f,\n    name="p",\n    # TODO more\n)\n',
     'p = flow(\n    f,\n    name="p",\n    id="I",\n    # TODO more\n)\n'),
    ('p = flow(\n    f,\n    name="p",)\n', 'p = flow(\n    f,\n    name="p",\n    id="I",\n)\n'),
    ('p = flow(f, name="p",)\n', 'p = flow(f, name="p", id="I",)\n'),
    ('p = flow(f, name="p" )\n', 'p = flow(f, name="p", id="I" )\n'),
])
def test_add_ids_keeps_comments_and_trailing_commas(src, expected):
    text, changes = add_ids(src, lambda _d: "I")
    assert text == expected and len(changes) == 1
    ast.parse(text.replace('"I"', '"0123abcdef45"'))


@pytest.mark.parametrize("src, expected", [
    ('p = flow(f, name=("p"))\n', 'p = flow(f, name=("p"), id="I")\n'),
    ('p = flow(\n    f,\n    name=("p"  # (x)\n    )\n)\n',
     'p = flow(\n    f,\n    name=("p"  # (x)\n    ),\n    id="I",\n)\n'),
    ('@step(\n    output="a"  # why, really\n)\ndef f(): ...\n',
     '@step(\n    output="a",  # why, really\n    id="I",\n)\ndef f(): ...\n'),
    ('@step(\r\n    output="a",\r\n)\r\ndef f(): ...\r\n',
     '@step(\r\n    output="a",\r\n    id="I",\r\n)\r\ndef f(): ...\r\n'),
    ('@step(output="a",\r\n      name="b")\r\ndef f(): ...\r\n',
     '@step(output="a",\r\n      name="b",\r\n      id="I",\r\n)\r\ndef f(): ...\r\n'),
])
def test_add_ids_keeps_grouping_parens_comment_commas_and_crlf(src, expected):
    text, changes = add_ids(src, lambda _d: "I")
    assert text == expected and len(changes) == 1


def test_add_ids_handles_a_bare_decorator_and_a_trailing_paren():
    src = '@step\ndef a(x: float) -> float:\n    return x\n\nterm = flow(\n    a,\n    name="t")'
    text, changes = add_ids(src)
    ast.parse(text)
    assert '@step(id="' in text
    assert 'name="t",\n    id="' in text  # trailing paren case is reformatted to paren-on-own-line
    assert text.endswith(')')


def test_add_ids_is_idempotent():
    once, _ = add_ids(PIPELINE)
    twice, changes = add_ids(once)
    assert twice == once and changes == []


def test_add_ids_leaves_anonymous_flows_and_existing_ids_untouched():
    src = 'pipeline = flow(a, b)\nwrapped = step(c, id="0123abcdef45")\n'
    text, changes = add_ids(src)
    assert text == src and changes == []


# ---- flow id + step id is a global reference --------------------------------

def test_flow_and_step_ids_form_a_global_reference():
    @step(output="x", id="aaaaaaaaaaaa")
    def one(x: float) -> float:
        return x

    root = flow(flow(one, name="inner", id="bbbbbbbbbbbb"), name="root", id="cccccccccccc")
    by_path = {n.origin.path: n.origin for n in iter_nodes(engine.to_ir(root))}
    assert by_path["root"].id == "cccccccccccc"
    assert by_path["root/inner"].id == "bbbbbbbbbbbb"
    assert by_path["root/inner/one"].id == "aaaaaaaaaaaa"


# ---- generator safety (git fixture) -----------------------------------------

def test_generate_adds_ids_to_a_clean_tree(repo: Path):
    (repo / "pipeline.py").write_text(PIPELINE)
    _commit(repo)
    report = generate(repo)
    text = (repo / "pipeline.py").read_text()
    ast.parse(text)
    assert report.files == 1 and len(report.changes) == 5
    assert text.count('id="') == 5


def test_generate_finds_files_under_a_hidden_or_relative_path(repo: Path, monkeypatch):
    proj = repo / ".work" / "build" / "proj"
    proj.mkdir(parents=True)
    (proj / "pipeline.py").write_text(PIPELINE)
    (repo / "other").mkdir()
    _commit(repo)
    assert len(generate(proj, check=True).changes) == 5
    monkeypatch.chdir(repo / "other")
    assert len(generate("../.work/build/proj", check=True).changes) == 5


def test_generate_changes_only_the_ids_in_a_file_with_exotic_characters(repo: Path):
    original = ("\ufeff# note\u2028 \x0c \x85 \x0b é\nfrom decikit.pipeline import step\n\n"
                "@step\ndef f(x: int) -> int:\n    return x\n\n\x0c\n"
                "@step(output='é')  # \x85\ndef g(x: int) -> int:\n    return x\r\n").encode()
    (repo / "pipeline.py").write_bytes(original)
    _commit(repo)
    assert len(generate(repo).changes) == 2
    rewritten = (repo / "pipeline.py").read_bytes()
    assert rewritten != original
    stripped = re.sub(rb'(?:, )?id="[0-9a-f]{12}"|\(id="[0-9a-f]{12}"\)', b"", rewritten)
    assert stripped == original


@pytest.mark.parametrize("mode", [0o755, 0o640])
def test_generate_keeps_the_file_mode(repo: Path, mode: int):
    (repo / "pipeline.py").write_text(PIPELINE)
    (repo / "pipeline.py").chmod(mode)
    _commit(repo)
    generate(repo)
    assert (repo / "pipeline.py").stat().st_mode & 0o777 == mode


def test_generate_refuses_a_git_ignored_file(repo: Path):
    (repo / "pipeline.py").write_text(PIPELINE)
    (repo / "scratch_local.py").write_text(PIPELINE)
    (repo / ".gitignore").write_text("scratch_local.py\n")
    _commit(repo)
    with pytest.raises(IdError, match="scratch_local.py"):
        generate(repo)
    assert (repo / "pipeline.py").read_text() == PIPELINE
    assert (repo / "scratch_local.py").read_text() == PIPELINE


def test_generate_refuses_a_dirty_tree(repo: Path):
    (repo / "pipeline.py").write_text(PIPELINE)
    _commit(repo)
    (repo / "stray.py").write_text("x = 1\n")
    with pytest.raises(IdError, match="not clean"):
        generate(repo)


def test_generate_refuses_outside_a_git_repository(tmp_path: Path):
    (tmp_path / "pipeline.py").write_text(PIPELINE)
    with pytest.raises(IdError, match="not inside a git repository"):
        generate(tmp_path)


def test_generate_aborts_on_a_syntax_error_without_writing(repo: Path):
    good = repo / "good.py"
    good.write_text('@step(output="x")\ndef a(x: float) -> float:\n    return x\n')
    (repo / "bad.py").write_text("def broken(:\n")
    _commit(repo)
    before = good.read_text()
    with pytest.raises(IdError, match="syntax error"):
        generate(repo)
    assert good.read_text() == before


def test_generate_writes_nothing_when_an_insertion_would_not_parse(repo: Path, monkeypatch):
    from decikit._tooling.cli import ids
    (repo / "pipeline.py").write_text(PIPELINE)
    _commit(repo)
    monkeypatch.setattr(ids, "_insert_kwarg", lambda source, offs, call, fragment: (0, 0, "("))
    with pytest.raises(IdError, match="would break"):
        generate(repo)
    assert (repo / "pipeline.py").read_text() == PIPELINE


def test_generate_rejects_a_duplicate_id(repo: Path):
    (repo / "pipeline.py").write_text(
        '@step(output="x", id="aaaaaaaaaaaa")\ndef a(x: float) -> float:\n    return x\n\n'
        '@step(output="y", id="aaaaaaaaaaaa")\ndef b(y: float) -> float:\n    return y\n'
    )
    _commit(repo)
    with pytest.raises(IdError, match="duplicate id"):
        generate(repo)


def test_generate_fix_reassigns_the_later_copy(repo: Path):
    (repo / "pipeline.py").write_text(
        '@step(output="x", id="aaaaaaaaaaaa")\ndef a(x: float) -> float:\n    return x\n\n'
        '@step(output="y", id="aaaaaaaaaaaa")\ndef b(y: float) -> float:\n    return y\n'
    )
    _commit(repo)
    report = generate(repo, fix=True)
    text = (repo / "pipeline.py").read_text()
    assert text.count('id="aaaaaaaaaaaa"') == 1  # the first copy keeps it
    assert len(report.changes) == 1
    assert len(set(re.findall(r'id="([0-9a-f]{12})"', text))) == 2


def test_generate_rejects_a_malformed_id(repo: Path):
    (repo / "pipeline.py").write_text('@step(output="x", id="short")\ndef a(x: float) -> float:\n    return x\n')
    _commit(repo)
    with pytest.raises(IdError, match="12 lowercase hex"):
        generate(repo)


def test_generate_rejects_an_invalid_step_name(repo: Path):
    (repo / "pipeline.py").write_text('pipe = flow(a, name="bad/name")\n')
    _commit(repo)
    with pytest.raises(IdError, match="must be a non-empty string"):
        generate(repo)


def test_generate_check_reports_without_writing(repo: Path):
    (repo / "pipeline.py").write_text(PIPELINE)
    _commit(repo)
    before = (repo / "pipeline.py").read_text()
    report = generate(repo, check=True)
    assert len(report.changes) == 5 and report.files == 1
    assert (repo / "pipeline.py").read_text() == before


# ---- evolution scenarios (rename / extract / reorder / user-supplied id) ----

def test_user_supplied_ids_are_preserved(repo: Path):
    (repo / "pipeline.py").write_text(
        '@step(output="x", id="0123abcdef45")\ndef a(x: float) -> float:\n    return x\n\n'
        'pipe = flow(a, name="p")\n'
    )
    _commit(repo)
    report = generate(repo)
    text = (repo / "pipeline.py").read_text()
    assert 'id="0123abcdef45"' in text
    assert [c[2] for c in report.changes] == ["p"]


def test_committed_ids_survive_a_rename(repo: Path):
    (repo / "pipeline.py").write_text(
        '@step(output="x")\ndef a(x: float) -> float:\n    return x\n\npipe = flow(a, name="p")\n'
    )
    _commit(repo)
    generate(repo)
    _commit(repo, "ids")
    text = (repo / "pipeline.py").read_text()
    id_ = text.split('id="')[1].split('"')[0]
    (repo / "pipeline.py").write_text(text.replace("def a", "def a_renamed"))
    _commit(repo, "rename")
    assert generate(repo).changes == []
    assert f'id="{id_}"' in (repo / "pipeline.py").read_text()


def test_committed_ids_survive_reordering(repo: Path):
    (repo / "pipeline.py").write_text(
        'from decikit.pipeline.steps import flow, step\n\n'
        '@step(output="x")\ndef a(x: float) -> float:\n    return x\n\n'
        '@step(output="y")\ndef b(y: float) -> float:\n    return y\n\n'
        'pipe = flow(a, b, name="p")\n'
    )
    _commit(repo)
    generate(repo)
    _commit(repo, "ids")
    text = (repo / "pipeline.py").read_text()
    (repo / "pipeline.py").write_text(text.replace("flow(a, b,", "flow(b, a,"))
    _commit(repo, "reorder")
    assert generate(repo).changes == []


def test_committed_ids_survive_extraction(repo: Path):
    (repo / "pipeline.py").write_text(
        'from decikit.pipeline.steps import flow, step\n\n'
        '@step(output="x")\ndef a(x: float) -> float:\n    return x\n\n'
        'pipe = flow(a, name="p")\n'
    )
    _commit(repo)
    generate(repo)
    _commit(repo, "ids")
    text = (repo / "pipeline.py").read_text()
    decl = text.split("pipe =")[0]
    id_ = decl.split('id="')[1].split('"')[0]
    (repo / "helpers.py").write_text(decl)
    (repo / "pipeline.py").write_text('from helpers import a\n\npipe = flow(a, name="p", id="bbbbbbbbbbbb")\n')
    _commit(repo, "extract")
    assert generate(repo).changes == []
    assert f'id="{id_}"' in (repo / "helpers.py").read_text()


def test_cli_ids_adds_ids(repo: Path, monkeypatch):
    (repo / "pipeline.py").write_text(PIPELINE)
    _commit(repo)
    monkeypatch.chdir(repo)
    result = CliRunner().invoke(cli, ["ids"])
    assert result.exit_code == 0, result.output
    assert "added 5 id(s) in 1 file(s)" in result.output


def test_a_pipeline_without_ids_still_runs_and_describes():
    # Migration: an existing project that never runs `decikit ids` is unchanged —
    # no id is required, and identity falls back to the derived path/source.
    def ratio(income: float, debt: float) -> float:
        return debt / income

    def approved(ratio: float) -> bool:
        return ratio <= 0.4

    pipeline = flow(ratio, approved, name="credit")
    out = pipeline.run(pl.DataFrame({"income": [1000.0], "debt": [200.0]}))
    assert out["approved"].to_list() == [True]

    desc = describe(pipeline)
    assert desc.flow.flow_id is None  # derived identity only, until ids are committed
    assert sorted(n.path for n in desc.nodes) == ["credit", "credit/approved", "credit/ratio"]


def test_ids_cover_every_composite_constructor():
    COMPOSITES = ["flow", "dag", "branch", "loop", "each", "optimise"]

    src = "".join(f'x{i} = {kind}(name="n{i}")\n' for i, kind in enumerate(COMPOSITES))
    _, changes = add_ids(src)
    assert len(changes) == len(COMPOSITES)
