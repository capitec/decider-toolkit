"""Branches, loops and unknown-lineage frame steps: nested structure kept, versions merged."""
from __future__ import annotations

import pytest

from decikit.pipeline.steps import branch, flow, frame_step, loop, step
from decikit.pipeline._engine.wiring import Branch, Call, Loop, Sequence, resolve
from decikit.pipeline._engine.wiring.plan import walk
from decikit.pipeline._engine import to_ir
from decikit.exceptions import WiringError
from decikit.types.decimal import Decimal


def is_private(sector_code: int) -> bool:
    return sector_code == 1


@step(output="term_cap")
def cap_private(term_cap: float) -> float:
    return min(term_cap, 54.0)


@step(output="term_cap")
def cap_public(term_cap: float) -> float:
    return min(term_cap, 60.0)


def note(term_cap: float) -> float:
    return term_cap


def seed(requested_term: float) -> float:
    return requested_term


term_cap = step(seed, output="term_cap")


def test_a_branch_condition_may_be_a_column_name():
    plan = resolve(flow(term_cap, branch("on_card", cap_private, cap_public, modifies=["term_cap"], name="by")))
    _, fork = plan.root.children
    assert isinstance(fork, Branch) and fork.condition.node.origin.path == "by/on_card"
    (cond_read,) = fork.condition.reads
    assert cond_read.name == "on_card" and cond_read.producer is None
    assert {i.name for i in plan.inputs} == {"requested_term", "on_card"}


def test_walk_visits_every_call_in_execution_order():
    def more(term_cap: float) -> bool:
        return term_cap > 60.0

    pipeline = flow(term_cap, branch(is_private, cap_private, cap_public, modifies=["term_cap"], name="by"),
                    loop(more, cap_public, carries=["term_cap"], max_iterations=3, name="trim"))
    plan = resolve(pipeline)
    assert [r for r in walk(plan.root) if isinstance(r, Call)] == list(plan.calls)


def test_interface_of_a_branch_reads_a_column_name_condition():
    reads, writes = to_ir(branch("on_card", cap_private, cap_public, modifies=["term_cap"], name="by")).interface()
    assert reads == {"on_card", "term_cap"}
    assert writes == {"term_cap"}


def test_a_branch_merges_each_arms_version_of_what_it_modifies():
    plan = resolve(flow(term_cap, branch(is_private, cap_private, cap_public, modifies=["term_cap"], name="by")))
    seeded, fork = plan.root.children
    assert isinstance(fork, Branch) and fork.condition.node.origin.path == "by/is_private"
    (merge,) = fork.merges
    assert merge.version.producer == "by"
    assert [v.producer for v in merge.arms] == ["by/cap_private", "by/cap_public"]
    assert merge.prior is None
    assert fork.arms[0].reads[0] is seeded.writes[0]
    assert plan.outputs["term_cap"] is merge.version


def test_an_arm_that_leaves_a_modified_name_alone_keeps_the_prior_version():
    def keep(term_cap: float) -> float:
        return term_cap

    plan = resolve(flow(term_cap, branch(is_private, cap_private, keep, modifies=["term_cap"], name="by")))
    seeded, fork = plan.root.children
    (merge,) = fork.merges
    assert merge.arms[1] is None
    assert merge.prior is seeded.writes[0]


def test_a_modified_name_nothing_produced_before_is_an_input_column_when_an_arm_leaves_it():
    plan = resolve(branch(is_private, cap_private, note, modifies=["term_cap"], name="by"))
    assert plan.root.merges[0].prior.producer is None
    assert {i.name for i in plan.inputs} == {"sector_code", "term_cap"}


def test_every_version_includes_each_arm_and_the_merge():
    plan = resolve(flow(term_cap, branch(is_private, cap_private, cap_public, modifies=["term_cap"], name="by"))
                   .emit("term_cap@*"))
    assert [k for k in plan.outputs if "@" in k] == [
        "term_cap@seed", "term_cap@by/cap_private", "term_cap@by/cap_public", "term_cap@by",
    ]


def test_arm_writes_outside_modifies_and_the_condition_stay_inside_the_branch():
    def extra(term_cap: float) -> float:
        return term_cap

    arm = flow(cap_private, extra, name="private")
    plan = resolve(flow(term_cap, branch(is_private, arm, cap_public, modifies=["term_cap"], name="by")))
    assert set(plan.outputs) == {"requested_term", "sector_code", "term_cap"}
    assert isinstance(plan.root.children[1].arms[0], Sequence)


def test_a_modified_name_no_arm_writes_is_an_error():
    with pytest.raises(ValueError, match="branch by: modifies 'band', but no arm writes it"):
        resolve(flow(term_cap, branch(is_private, cap_private, cap_public, modifies=["band"], name="by")))


def keep_going(best: float) -> bool:
    return best < 10


@step(output="best")
def improve(best: float, step_size: float) -> float:
    return best + step_size


def test_a_loop_carries_one_version_through_its_iterations():
    plan = resolve(loop(keep_going, improve, carries=["best"], max_iterations=5, name="search"))
    lp = plan.root
    assert isinstance(lp, Loop)
    (carry,) = lp.carries
    assert carry.version.producer == "search"
    assert carry.initial.producer is None
    assert carry.last.producer == "search/improve"
    assert lp.condition.reads[0] is carry.version
    assert lp.body.reads[0] is carry.version
    assert plan.outputs["best"] is carry.version
    assert [i.name for i in plan.inputs] == ["best", "step_size"]


def test_a_carry_the_body_never_writes_is_an_error():
    def other(best: float) -> float:
        return best

    with pytest.raises(ValueError, match="loop search: carries 'best', but the body never writes it"):
        resolve(loop(keep_going, other, carries=["best"], max_iterations=5, name="search"))


def test_a_loop_condition_reading_what_only_the_body_produces_is_an_error():
    def done(score: float) -> bool:
        return score > 1

    @step(outputs=("best", "score"))
    def body(best: float) -> tuple[float, float]:
        return best, best

    with pytest.raises(ValueError, match="search/done reads 'score' as an input column"):
        resolve(loop(done, body, carries=["best"], max_iterations=5, name="search"))


def enrich(df):
    return df


def test_names_read_after_an_unknown_lineage_frame_come_from_it():
    barrier = frame_step(enrich)

    def ratio(disposable_income: float, instalment: float) -> float:
        return disposable_income / instalment

    plan = resolve(flow(barrier, ratio))
    frame, call = plan.calls
    assert frame.reads is None
    assert [v.name for v in frame.writes] == ["disposable_income", "instalment"]
    assert all(v.producer == "enrich" for v in call.reads)
    assert plan.inputs == ()


def test_a_name_produced_after_the_frame_is_read_from_its_producer():
    def a(x: float) -> float:
        return x

    def b(a: float) -> float:
        return a

    plan = resolve(flow(frame_step(enrich), a, b))
    _, first, second = plan.calls
    assert second.reads[0] is first.writes[0]


def test_a_frame_with_known_columns_is_no_barrier():
    known = frame_step(enrich, name="join", reads={"client_id": int}, writes={"bureau_score": float})

    def risky(bureau_score: float) -> bool:
        return bureau_score < 600

    plan = resolve(flow(known, risky))
    frame, call = plan.calls
    assert [v.producer for v in frame.reads] == [None]
    assert call.reads[0] is frame.writes[0]


def test_a_barrier_inside_an_arm_may_write_what_the_branch_modifies():
    arm = flow(frame_step(enrich), note, name="framed")
    plan = resolve(flow(term_cap, branch(is_private, arm, cap_public, modifies=["term_cap"], name="by")))
    (merge,) = plan.root.children[1].merges
    assert merge.arms[0].producer == "by/framed/enrich"


def test_interface_of_a_branch_is_what_it_reads_and_modifies():
    reads, writes = to_ir(branch(is_private, cap_private, cap_public, modifies=["term_cap"], name="by")).interface()
    assert reads == {"sector_code", "term_cap"}
    assert writes == {"term_cap"}


def test_interface_of_a_loop_is_what_it_reads_and_carries():
    reads, writes = to_ir(loop(keep_going, improve, carries=["best"], max_iterations=5, name="s")).interface()
    assert reads == {"best", "step_size"}
    assert writes == {"best"}


def test_interface_of_a_flow_reads_only_from_outside():
    def a(x: float) -> float:
        return x

    def b(a: float, y: float) -> float:
        return a + y

    assert to_ir(flow(a, b)).interface() == ({"x", "y"}, {"a", "b"})


def test_every_call_in_the_tree_is_in_the_flat_list_once():
    plan = resolve(flow(term_cap, branch(is_private, cap_private, cap_public, modifies=["term_cap"], name="by")))
    seen = []

    def calls(r):
        if isinstance(r, Call):
            seen.append(r)
        elif isinstance(r, Sequence):
            for c in r.children:
                calls(c)
        elif isinstance(r, Branch):
            calls(r.condition)
            for arm in r.arms:
                calls(arm)

    calls(plan.root)
    assert seen == list(plan.calls)


@step(outputs=("term_cap", "flag"))
def cap_and_flag(term_cap: float) -> tuple[float, bool]:
    return min(term_cap, 54.0), True


def flagged(flag: bool) -> bool:
    return flag


def _by(arm=cap_and_flag):
    return branch(is_private, arm, cap_public, modifies=["term_cap"], name="by")


def test_reading_a_name_only_an_arm_writes_is_an_error_naming_arm_and_modifies():
    with pytest.raises(WiringError, match=r"flagged reads 'flag', but the only step writing it, by/cap_and_flag, "
                                          r"is inside branch by, which passes on only modifies=\['term_cap'\]"):
        resolve(flow(term_cap, _by(), flagged))


def test_reading_the_branch_condition_after_the_branch_is_an_error():
    def uses_condition(is_private: bool) -> bool:
        return is_private

    with pytest.raises(WiringError, match="only step writing it, by/is_private, is inside branch by"):
        resolve(flow(term_cap, _by(), uses_condition))


def test_emitting_an_arm_only_name_by_bare_name_points_at_its_path():
    with pytest.raises(WiringError, match="Emit that version as 'flag@by/cap_and_flag'"):
        resolve(flow(term_cap, _by()).emit("flag"))


def test_arm_writes_and_the_condition_are_emittable_by_path():
    plan = resolve(flow(term_cap, _by()).emit("flag@by/cap_and_flag", "is_private@by/is_private"))
    assert plan.outputs["flag@by/cap_and_flag"].producer == "by/cap_and_flag"
    assert plan.outputs["is_private@by/is_private"].producer == "by/is_private"


def test_an_arm_intermediate_nothing_reads_after_the_branch_is_fine():
    assert "flag" not in resolve(flow(term_cap, _by())).outputs


def test_listing_the_arm_write_in_modifies_passes_it_on():
    by = branch(is_private, cap_and_flag, cap_public, modifies=["term_cap", "flag"], name="by")
    plan = resolve(flow(term_cap, by, flagged))
    assert plan.calls[-1].reads[0].producer == "by"


def test_reading_a_name_only_a_loop_body_writes_is_an_error():
    @step(outputs=("best", "tries"))
    def body(best: float) -> tuple[float, int]:
        return best + 1, 1

    def report(tries: int) -> int:
        return tries

    searched = loop(keep_going, body, carries=["best"], max_iterations=5, name="search")
    with pytest.raises(WiringError, match=r"inside loop search, which passes on only carries=\['best'\]"):
        resolve(flow(searched, report))


@step(output="amt")
def two_dp(a: Decimal[18, 2]) -> Decimal[18, 2]:
    return a


@step(output="amt")
def four_dp(b: Decimal[18, 4]) -> Decimal[18, 4]:
    return b


def small(flag: bool) -> bool:
    return flag


def test_branch_arms_writing_one_name_at_different_decimal_scales_are_an_error():
    with pytest.raises(WiringError, match="arms disagree on the type of 'amt'.*scale 2.*scale 4"):
        resolve(branch(small, two_dp, four_dp, modifies=["amt"], name="by_flag"))


def test_a_branch_arm_and_the_untouched_prior_at_different_decimal_scales_are_an_error():
    with pytest.raises(WiringError, match="arms disagree on the type of 'amt'"):
        resolve(flow(two_dp, branch(small, four_dp, modifies=["amt"], name="by_flag")))


def test_branch_arms_at_one_decimal_scale_merge():
    @step(output="amt")
    def other(c: Decimal[18, 2]) -> Decimal[18, 2]:
        return c

    resolve(branch(small, two_dp, other, modifies=["amt"], name="by_flag"))


def test_a_loop_body_writing_its_carry_at_another_decimal_scale_is_an_error():
    @step(output="amt")
    def widen(amt: Decimal[18, 2]) -> Decimal[18, 4]:
        return amt

    def more(amt: Decimal[18, 2]) -> bool:
        return True

    with pytest.raises(WiringError, match="scale"):
        resolve(loop(more, widen, carries=["amt"], max_iterations=3, name="l"))


@step(output="amt")
def seed_two_dp(a: float) -> Decimal[18, 2]:
    return Decimal(a, 2)


def test_a_loop_body_writing_its_carry_at_another_decimal_scale_than_its_seed_is_an_error():
    @step(output="amt")
    def double(amt: Decimal[18, 2]) -> Decimal[18, 4]:
        return Decimal(amt, 4) * 2

    def more(amt: Decimal[18, 2]) -> bool:
        return amt < Decimal(150, 2)

    grow = loop(more, double, carries=["amt"], max_iterations=20, name="grow")
    with pytest.raises(WiringError, match="loop grow: the starting value and the body disagree on the type of "
                                          "'amt': seed_two_dp writes Decimal at scale 2, grow/double writes "
                                          "Decimal at scale 4"):
        resolve(flow(seed_two_dp, grow))


def test_an_undeclared_value_beside_a_decimal_takes_its_type():
    @step(output="amt")
    def bare(x):
        return x

    def more(n: int) -> bool:
        return n < 3

    merged = resolve(flow(branch(small, bare, two_dp, modifies=["amt"], name="by_flag")))
    assert merged.outputs["amt"].annotation == Decimal[18, 2]
    # The body's own scale, not a later writer's.
    carried = resolve(flow(bare, loop(more, two_dp, carries=["amt"], max_iterations=3, name="l"), four_dp).emit("amt@l"))
    assert carried.outputs["amt@l"].annotation == Decimal[18, 2]
    assert carried.outputs["amt"].annotation == Decimal[18, 4]


def test_an_input_column_is_the_decimal_its_reader_declares_whatever_reads_it_first():
    @step(output="seen")
    def see(amt):
        return amt

    @step(output="amt")
    def add(amt: Decimal[18, 2]) -> Decimal[18, 2]:
        return amt + 1

    for arms in ((see, add), (add, see)):
        plan = resolve(flow(branch(small, *arms, modifies=["amt"], name="by_flag")))
        (column,) = [v for v in plan.versions if v.producer is None and v.name == "amt"]
        assert column.annotation == Decimal[18, 2] == plan.outputs["amt"].annotation
        (undeclared,) = [c for c in plan.calls if c.node.origin.path == "by_flag/see"]
        assert undeclared.node.inputs[0].annotation == Decimal[18, 2]


def test_reading_a_column_a_branch_keeps_beside_a_decimal_at_another_type_is_an_error():
    @step(output="note")
    def skip() -> int:
        return 1

    @step(output="note")
    def as_float(amt: float) -> int:
        return 2

    @step(output="note")
    def as_four(amt: Decimal[18, 4]) -> int:
        return 2

    kept = flow(branch(small, skip, two_dp, modifies=["amt"], name="kept"), skip.named("after"), name="a")
    for reader, text in ((as_float, "as_float reads it as float"), (as_four, "as_four reads it as Decimal at scale 4")):
        with pytest.raises(WiringError, match=f"b/a/kept reads input column 'amt' as Decimal at scale 2, but b/{text}"):
            resolve(flow(branch(small, kept, reader, modifies=["note"], name="b")))


def test_a_loop_that_keeps_another_names_decimal_over_an_undeclared_start_is_an_error():
    @step(output="amt")
    def bare(x):
        return x

    @step(output="amt")
    def bump(amt):
        return amt + 1

    @step(output="note")
    def skip() -> int:
        return 1

    def more(n: int) -> bool:
        return n < 3

    pick = branch(small, bump, skip, modifies=["amt"], name="pick").relabel(reads={"amt": "base"})
    grow = loop(more, pick, carries=["amt"], max_iterations=3, name="grow")
    with pytest.raises(WiringError, match="loop grow: grow/pick writes 'amt' as a Decimal; annotate its starting value too"):
        resolve(flow(two_dp.relabel(writes={"amt": "base"}), bare, grow))


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
def test_a_loop_body_writing_a_float_into_an_int_carry_is_an_error(engine):
    @step(output="n")
    def start(x: float) -> int:
        return int(x)

    def small(n: float) -> bool:
        return n < 5.0

    @step(output="n")
    def grow(n: float) -> float:
        return n * 1.5

    p = flow(start, loop(small, grow, carries=["n"], max_iterations=10, name="g"), name="p")
    with pytest.raises(WiringError, match="the starting value and the body disagree on the type of 'n': "
                                          "p/start writes int, p/g/grow writes float"):
        p.compile(engine)
