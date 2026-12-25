import pytest

from decikit.pipeline import flow, step
from tests.fuzz import pool
from tests.fuzz.generate import case
from tests.fuzz.harness import ENGINES, failures, report, same, script
from tests.fuzz.known import KNOWN, known
from tests.fuzz.reference import expected

CHUNKS = [(ENGINES, start, 30) for start in range(0, 300, 30)]
CHUNKS += [(("interpreted",), start, 500) for start in range(300, 3800, 500)]


@pytest.mark.parametrize("engines, start, count", CHUNKS, ids=[f"{len(e)}-engines-from-{s}" for e, s, _ in CHUNKS])
def test_engines_agree_with_the_reference(engines, start, count):
    for seed in range(start, start + count):
        c = case(seed)
        if known(c.tree, "interpreted"):
            continue
        for way, wrong in failures(c, engines).items():
            if not known(c.tree, way):
                pytest.fail(report(seed, c, way, wrong), pytrace=False)


def bugs(*marks):
    return pytest.mark.parametrize("bug", [pytest.param(b, id=b.name, marks=[m(b) for m in marks]) for b in KNOWN])


@bugs(lambda b: pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"{b.why}. Fixed? Delete it from KNOWN"))
def test_a_known_bug_is_still_open(bug):
    assert not failures(bug.example)


@bugs()
def test_a_known_bug_matches_its_own_example(bug):
    assert known(bug.example.tree, "polars frame") == [bug.name]


def test_pool_steps_compile():
    """A step that falls back to Python by mistake would test nothing."""
    steps = [*pool.STEPS, *pool.CONDITIONS, *pool.TIERS]
    falls_back = [f for f in dict.fromkeys(steps) if flow(step(f), name="p").compile("fused").fallbacks()]
    assert falls_back == pool.IN_PYTHON


@pytest.mark.parametrize("way", ["frame", "record"])
def test_a_printed_script_runs_on_its_own(way):
    ran = 0
    for c in map(case, range(40)):
        answers = expected(c.tree, c.data)
        if known(c.tree, "interpreted") or not answers or None in answers:
            continue
        exec(script(c, "interpreted", way), names := {})
        got = names["result"].to_dicts() if way == "frame" else [names["result"]]
        assert same(answers[:len(got)], got)
        ran += 1
    assert ran > 5


def test_a_failure_is_cut_down_to_the_step_that_is_wrong(monkeypatch):
    monkeypatch.setitem(pool.FRAME_STEPS, pool.doubled, lambda a: 7.0)
    only = ("interpreted",)
    seed = next(s for s in range(500) if failures(case(s), only) and not known(case(s).tree, *only))
    text = report(seed, case(seed), *next(iter(failures(case(seed), only).items())))
    pipeline = next(line for line in text.splitlines() if line.startswith("pipe = "))
    assert text.startswith(f"seed {seed}, interpreted ") and "expected 7.0, got" in text
    assert "doubled.named(" in pipeline and "step(" not in pipeline
