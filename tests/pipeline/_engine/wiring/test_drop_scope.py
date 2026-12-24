"""A `drop` removes the value its name has when its own flow ends, not one a later step writes to the name."""
from __future__ import annotations

import polars as pl
import pytest

from decikit.exceptions import WiringError
from decikit.pipeline._engine.params import missing_as
from decikit.pipeline._engine.wiring import resolve
from decikit.pipeline.steps import branch, each, flow, frame_step, loop, step

ENGINES = ["interpreted", "stepped", "fused", "polars"]
ROW = {"points": 600.0, "preferred": True}


@step(output="score")
def bureau_score(points: float) -> float:
    return points


@step(output="grade")
def grade(points: float) -> int:
    return 1 if points > 500 else 2


@step(output="score")
def final_score(grade: int) -> float:
    return 1000.0 / grade


@step(output="score")
def points_score(points: float) -> float:
    return points * 2


@step(output="doubled")
def doubled(points: float) -> float:
    return points * 2


@frame_step(reads=["score"], writes={"rank": pl.Float64})
def rank(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(rank=pl.col("score").rank())


def preferred(preferred: bool) -> bool:
    return preferred


def below_limit(score: float) -> bool:
    return score < 1000


bureau = flow(bureau_score, grade, name="bureau").drop("score")
rescored = flow(bureau, final_score, name="rescored")


def _run(pipeline, engine, row=ROW):
    out = pipeline.run(pl.DataFrame([row]), engine=engine).to_dicts()[0]
    if engine != "polars":
        assert pipeline.compile(engine).run(dict(row)) == out
    return out


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pipeline", [
    flow(bureau, final_score, name="app"),
    flow(bureau, final_score, name="app").emit("score"),
    # The dropping flow never had a `score`, so there is nothing of its own to remove.
    flow(flow(grade, name="only_grade").drop("score"), final_score, name="app"),
    flow(bureau, branch(preferred, final_score, points_score, modifies=["score"], name="either"), name="app"),
    flow(branch(preferred, rescored, points_score, modifies=["score"], name="either"), name="app"),
], ids=["written_later", "written_later_and_emitted", "never_had_it", "written_by_a_later_branch", "rewritten_in_an_arm"])
def test_a_later_write_of_a_name_an_inner_flow_drops_is_output(pipeline, engine):
    assert _run(pipeline, engine)["score"] == 1000.0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pipeline, left", [
    (flow(bureau, final_score, step(below_limit, output="low"), name="app"), {"low": False}),
    (flow(branch(preferred, bureau, grade, modifies=["grade"], name="either"), name="app"), {"grade": 1}),
], ids=["rewritten_and_used_up", "hidden_by_a_branch"])
def test_a_drop_of_a_final_value_is_accepted_even_if_the_name_never_reaches_the_output(pipeline, left, engine):
    assert _run(pipeline, engine) == ROW | left


@pytest.mark.parametrize("engine", ENGINES)
def test_a_column_an_inner_flow_drops_is_still_read_by_later_steps(engine):
    @frame_step(reads=["doubled"], writes={"next": pl.Float64})
    def following(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(next=pl.col("doubled") + 1)

    @step(output="limit")
    def limit(points: float = missing_as(0.0)) -> float:
        return points * 10

    # The frame step splits the polars engine's plan, so `limit` runs after the segment holding the drop.
    pipeline = flow(flow(doubled, name="unit").drop("points"), following, limit, name="app")
    assert _run(pipeline, engine) == {"preferred": True, "next": 1201.0, "limit": 6000.0}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("more, end, left", [
    ((), lambda p: p, {"next": 1201.0, "score": 1201.0}),
    (("best", "again"), lambda p: p.drop("score"), {"best": 1201.0}),
    (("best", "low"), lambda p: p.emit("score"), {"next": 1201.0, "best": 1201.0, "score": 1201.0, "low": False}),
], ids=["rewritten", "rewritten_twice_and_dropped", "rewritten_read_and_emitted"])
def test_a_dropped_value_a_later_step_reads_is_rewritten_across_frame_steps(more, end, left, engine):
    @step(output="twice")
    def twice(score: float) -> float:
        return score * 2

    @frame_step(reads=["twice"], writes={"next": pl.Float64})
    def following(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(next=pl.col("twice") + 1)

    @frame_step(reads=["score"], writes={"best": pl.Float64})
    def best(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(best=pl.col("score").max())

    @step(output="score")
    def rescore(twice: float) -> float:
        return twice + 1

    @step(output="score")
    def again(next: float) -> float:
        return next * 2

    steps = {"best": best, "again": again, "low": step(below_limit, output="low")}
    unit = flow(bureau_score, name="unit").drop("score")
    pipeline = end(flow(unit, twice, following, rescore, *(steps[m] for m in more), name="app"))
    assert _run(pipeline, engine) == ROW | left


@pytest.mark.parametrize("engine", ENGINES)
def test_a_dropped_value_does_not_clash_with_an_arm_using_the_name_before_the_later_write(engine):
    @step(output="band")
    def band(score: float) -> int:
        return int(score > 1000)

    @step(output="band")
    def no_band(points: float) -> int:
        return -1

    @frame_step(reads=["points"], writes={"next": pl.Float64})
    def following(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(next=pl.col("points") + 1)

    arm = flow(points_score, band, name="arm")
    pipeline = flow(bureau, following, branch(preferred, arm, no_band, modifies=["band"], name="either"),
                    following.relabel(writes={"next": "after"}).named("again"), final_score, name="app")
    assert _run(pipeline, engine) == ROW | {"next": 601.0, "band": 1, "after": 601.0, "score": 1000.0}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_carry_rewritten_after_an_inner_drop_is_output(engine):
    @step(output="seen")
    def seen(score: float) -> float:
        return score

    @step(output="score")
    def double_score(score: float) -> float:
        return score * 2

    body = flow(flow(seen, name="peek").drop("score"), double_score, name="body")
    pipeline = flow(bureau_score, loop(below_limit, body, carries=["score"], max_iterations=5, name="grow"), name="app")
    assert _run(pipeline, engine)["score"] == 1200.0


@pytest.mark.parametrize("engine", ENGINES)
def test_an_outer_emit_brings_back_a_value_an_inner_flow_dropped(engine):
    assert _run(flow(bureau, name="app").emit("score"), engine)["score"] == 600.0
    assert _run(flow(flow(grade, name="g").drop("points"), name="app").emit("points"), engine)["points"] == 600.0


@step(output="limit")
def limit(score: float) -> float:
    return score * 2


@step(output="score")
def trial_score(limit: float) -> float:
    return limit / 10


@step(output="limit")
def raise_limit(limit: float) -> float:
    return limit + 500


def small_limit(limit: float) -> bool:
    return limit < 2000


flat_limit = doubled.relabel(writes={"doubled": "limit"})
emitting = flow(bureau_score, limit, name="unit").emit("score")
trial = flow(trial_score, name="trial").drop("score")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("before, body", [
    (emitting, flow(trial, raise_limit, name="body")),
    (emitting, flow(trial_score, flow(raise_limit, name="rest").drop("score"), name="body")),
    (flat_limit, flow(flow(bureau_score, name="unit").emit("score"), trial, raise_limit, name="body")),
], ids=["emitted_before_the_loop", "dropped_by_the_next_flow", "emitted_in_the_body"])
def test_a_drop_in_a_loop_body_leaves_the_value_an_earlier_flow_emitted(before, body, engine):
    pipeline = flow(before, loop(small_limit, body, carries=["limit"], max_iterations=9, name="grow"), name="app")
    assert _run(pipeline, engine) == ROW | {"limit": 2200.0, "score": 600.0}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_drop_later_in_the_same_sequence_removes_a_name_an_earlier_flow_emitted(engine):
    # A bare emit gives the name's final value, which here is the one `trial` writes and drops.
    pipeline = flow(emitting, trial, name="app")
    assert _run(pipeline, engine) == ROW
    if engine != "polars":
        by_path = "score@unit/bureau_score"
        assert _run(pipeline.emit(by_path), engine) == ROW | {by_path: 600.0}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_drop_in_an_arm_leaves_the_value_an_earlier_flow_there_emitted(engine):
    arm = flow(emitting, trial, name="arm")
    pipeline = flow(branch(preferred, arm, flat_limit, modifies=["limit"], name="either"), name="app")
    assert _run(pipeline, engine) == ROW | {"limit": 1200.0, "score": 600.0}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pipeline, left", [
    (flow(branch(preferred, emitting, flat_limit, modifies=["limit"], name="either"),
          flow(grade, name="after").drop("score"), name="app"), {"limit": 1200.0, "grade": 1}),
    (flow(branch(preferred, flow(emitting, trial_score, name="arm").drop("score"),
                 flat_limit, modifies=["limit"], name="either"), name="app"),
     {"limit": 1200.0}),
], ids=["emitted_in_an_arm_before", "emitted_and_rewritten_inside"])
def test_a_drop_removes_a_value_emitted_before_the_flow_ends(pipeline, left, engine):
    assert _run(pipeline, engine) == ROW | left


@pytest.mark.parametrize("engine", ENGINES)
def test_an_arm_dropping_its_own_value_leaves_the_outer_one_in_the_output(engine):
    @step(output="points")
    def halve(points: float) -> float:
        return points / 2

    arm = flow(halve, grade, name="arm").drop("points")
    pipeline = flow(branch(preferred, arm, grade, modifies=["grade"], name="either"), name="app")
    assert _run(pipeline, engine) == {"preferred": True, "points": 600.0, "grade": 2}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_later_frame_step_can_read_what_an_outer_step_wrote_after_the_drop(engine):
    out = _run(flow(bureau, final_score, rank, name="app").emit("score"), engine)
    assert (out["score"], out["rank"]) == (1000.0, 1.0)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pipeline, gone", [
    (flow(bureau, doubled, name="app"), "score"),
    (flow(bureau, final_score, name="app").drop("score"), "score"),
    (flow(branch(preferred, bureau, flow(points_score, name="b").drop("score"), modifies=["score"], name="either"),
          name="app"), "score"),
    (flow(bureau_score, loop(below_limit, flow(points_score, name="body").drop("score"), carries=["score"],
                             max_iterations=5, name="grow"), name="app"), "score"),
    (flow(flow(doubled, name="inner").drop("points"), grade, name="app"), "points"),
    (flow(flow(doubled, name="inner").drop("preferred"), step(preferred, output="flag"), name="app"), "preferred"),
], ids=["inner", "outer_too", "every_arm", "loop_body", "input_read_later", "input_first_read_later"])
def test_a_dropped_value_nothing_rewrites_stays_out_of_the_output(pipeline, gone, engine):
    assert gone not in _run(pipeline, engine)


@step(output="fee")
def fee(amount: float) -> float:
    return amount * 0.1


@step(output="total")
def total(amount: float) -> float:
    return amount * 2


@step(output="fee")
def total_fee(total: float) -> float:
    return total * 0.05


def large(amount: float) -> bool:
    return amount > 5


@pytest.mark.parametrize("item, where, name", [
    (flow(fee, name="item").drop("fee"), "item", "fee"),
    (flow(fee, name="item").drop("amount"), "item", "amount"),
    (flow(fee, name="item").drop("note"), "item", "note"),
    (flow(fee, name="item").drop("score"), "item", "score"),
    (flow(branch(large, flow(fee, name="arm").drop("note"), fee, modifies=["fee"], name="either"), name="item"),
     "item/either/arm", "note"),
    (flow(branch(large, flow(fee, name="arm").drop("fee"), fee, modifies=["fee"], name="either"), name="item"),
     "item/either/arm", "fee"),
], ids=["written", "read", "unread_key", "outer_value", "in_an_arm", "passed_on_by_a_branch"])
def test_a_drop_in_an_item_of_a_field_or_an_outer_column_is_an_error(item, where, name):
    outer_fee = doubled.relabel(writes={"doubled": "fee"})
    pipeline = flow(bureau_score, outer_fee, each("items", item, output="lines", name="each"), name="app")
    with pytest.raises(WiringError, match=rf"^app/each/{where}: drop\('{name}'\): '{name}' is an internal value"):
        resolve(pipeline)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("item, fields", [
    (flow(flow(total, total_fee, name="unit").drop("total"), step(large, output="total"), name="item"),
     {"fee": 1.0, "total": True}),
    (flow(branch(large, flow(total, fee, name="arm").drop("total"), fee, modifies=["fee"], name="either"), name="item"),
     {"fee": 1.0}),
], ids=["rewritten", "local_to_an_arm"])
def test_an_item_may_drop_a_value_it_does_not_gather(item, fields, engine):
    row = ROW | {"items": [{"amount": 10.0, "note": "item"}], "note": "app"}
    outer_total = doubled.relabel(writes={"doubled": "total"})
    lines = each("items", item, output="lines", name="each")
    left = row | {"lines": [{"amount": 10.0, "note": "item"} | fields]}
    assert _run(flow(lines, name="app"), engine, row) == left
    assert _run(flow(outer_total, lines, name="app"), engine, row) == left | {"total": 1200.0}
    # The frame step puts the outer `total` in another segment of the polars engine than the item.
    split = flow(lines, bureau_score, rank, outer_total, name="app")
    assert _run(split, engine, row) == left | {"rank": 1.0, "total": 1200.0}
