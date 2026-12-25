"""Editing a live session: replace or delete a step, keep what's upstream, re-run what's downstream."""
# No `from __future__ import annotations`: the config's pydantic fields resolve against this module.
from collections import Counter

import polars as pl
import pytest
from polars import col

from decikit.pipeline.steps import ConfigurableStep, Value, allow_fallback, branch, each, flow, frame_step, step
from decikit.pipeline._engine.run import SteppedEngine
from decikit.pipeline._engine.debug import EVENT, Edited, Paused
from decikit.exceptions import EngineError, HiddenStateWarning, WiringError
from decikit.lab.testing import no_recompile

MODES = ("interpreted", "stepped", "fused")

CALLS: Counter = Counter()


@allow_fallback   # the call counter is Python state, so the step runs in Python
def disposable_income(net_income: float, expenses: float) -> float:
    CALLS["disposable_income"] += 1
    return net_income - expenses


def affordability_ratio(disposable_income: float, instalment: float) -> float:
    return disposable_income / instalment


def headroom(affordability_ratio: float) -> float:
    return affordability_ratio - 1.0


@step(output="affordability_ratio")
def halved_ratio(disposable_income: float, instalment: float) -> float:
    return disposable_income / instalment / 2.0


pipeline = flow(disposable_income, affordability_ratio, headroom)
edited = flow(disposable_income, halved_ratio.named("affordability_ratio"), headroom)
FRAME = pl.DataFrame({
    "net_income": [9200.0, 4100.0, 15000.0],
    "expenses":   [3100.0, 1500.0,  6000.0],
    "instalment": [1200.0,  800.0,  2500.0],
})


def test_replacing_a_step_changes_downstream_values_and_runs_nothing_upstream_again():
    s = pipeline.session(FRAME)
    s.resume()
    upstream = s.state.read(s.state.versions("disposable_income")[0])[0]
    calls = CALLS["disposable_income"]
    cp = s.replace("affordability_ratio", halved_ratio)
    assert (cp.origin.path, cp.when) == ("affordability_ratio", "before")
    assert s.events[-2:] == [Edited("replace", "affordability_ratio"), Paused(cp.origin, "before", "edit")]
    s.resume()
    assert CALLS["disposable_income"] == calls
    assert s.state.read(s.state.versions("disposable_income")[0])[0] is upstream
    out = s.output()
    assert out.equals(edited.run(FRAME))
    assert out["headroom"].to_list() != pipeline.run(FRAME)["headroom"].to_list()


@pytest.mark.parametrize("mode", MODES)
def test_replace_mid_session_gives_the_edited_pipelines_output_in_every_mode(mode):
    s = pipeline.session(FRAME, engine=mode)
    s.break_at("headroom")
    s.resume()
    s.replace("affordability_ratio", halved_ratio)
    s.clear_break("headroom")
    assert s.resume() is None
    assert s.output().equals(edited.run(FRAME))


@pytest.mark.parametrize("mode", MODES)
def test_an_edit_downstream_of_the_pause_keeps_the_session_where_it_was(mode):
    s = pipeline.session(FRAME, engine=mode)
    s.break_at("disposable_income")
    s.resume()
    s.set("net_income", 5000.0)
    cp = s.replace("headroom", step(headroom, name="headroom"))
    assert (cp.origin.path, cp.when) == ("disposable_income", "before")
    s.resume()
    assert s.value("disposable_income").to_list() == [1900.0, 3500.0, -1000.0]


def test_an_edited_session_keeps_the_engine_it_was_opened_with():
    s = pipeline.session(FRAME, engine="stepped")
    s.replace("affordability_ratio", halved_ratio)
    assert s.executable.engine == SteppedEngine()


def test_replacing_before_the_run_starts_just_swaps_the_pipeline():
    s = pipeline.session(FRAME)
    assert s.replace("affordability_ratio", halved_ratio) is None
    s.resume()
    assert s.output().equals(edited.run(FRAME))


def ratio_of_one(disposable_income: float) -> float:
    return 1.0


def test_the_replacement_takes_the_old_steps_name_and_path():
    s = pipeline.session(FRAME)
    s.replace("affordability_ratio", step(ratio_of_one, output="affordability_ratio"))
    assert "affordability_ratio" in [p for p, _ in s.executable.step.walk()]


@step(output="term_cap")
def cap_at_54(term_cap: float) -> float:
    return min(term_cap, 54.0)


@step(output="term_cap")
def cap_at_48(term_cap: float) -> float:
    return min(term_cap, 48.0)


def term_cap(requested_term: float) -> float:
    return min(requested_term, 60.0)


def instalment_months(term_cap: float) -> float:
    return term_cap * 1.0


waterfall = flow(term_cap, cap_at_54, cap_at_48, instalment_months)
TERMS = pl.DataFrame({"requested_term": [72.0, 50.0, 84.0]})


@pytest.mark.parametrize("mode", MODES)
def test_deleting_a_waterfall_layer_leaves_the_layer_before_it(mode):
    s = waterfall.session(TERMS, engine=mode)
    s.resume()
    assert s.output()["instalment_months"].to_list() == [48.0, 48.0, 48.0]
    s.delete("cap_at_48")
    s.resume()
    assert s.output()["instalment_months"].to_list() == [54.0, 50.0, 54.0]
    assert [v.producer for v in s.state.versions("term_cap@*")] == ["term_cap", "cap_at_54"]


def test_deleting_the_only_producer_of_a_read_name_raises_and_leaves_the_session_alone():
    s = pipeline.session(FRAME)
    s.break_at("headroom")
    cp = s.resume()
    events, executable = list(s.events), s.executable
    with pytest.raises(WiringError, match="nothing produces 'affordability_ratio', which 'headroom' reads"):
        s.delete("affordability_ratio")
    assert s.events == events and s.executable is executable and s.current == cp
    s.resume()
    assert s.output().equals(pipeline.run(FRAME))


def test_deleting_the_last_step_of_a_finished_run_finishes_again():
    s = waterfall.session(TERMS)
    s.resume()
    assert s.delete("instalment_months") is None
    assert s.finished and "instalment_months" not in s.output().columns


@step(output="instalment")
def with_fee(instalment: float) -> float:
    return instalment + 50.0


def test_a_pipeline_that_overwrites_an_input_column_can_be_edited():
    s = flow(with_fee, disposable_income, affordability_ratio, headroom).session(FRAME)
    s.resume()
    s.replace("affordability_ratio", halved_ratio)
    s.resume()
    assert s.output().equals(flow(with_fee, disposable_income, halved_ratio.named("affordability_ratio"),
                                  headroom).run(FRAME))


def test_a_missing_path_is_a_key_error():
    with pytest.raises(KeyError, match="no step at 'nope'"):
        pipeline.session(FRAME).delete("nope")


nested = flow(disposable_income, flow(affordability_ratio, headroom, name="inner"))


@pytest.mark.parametrize("mode", MODES)
def test_replace_inside_a_nested_named_flow(mode):
    s = nested.session(FRAME, engine=mode)
    s.resume()
    s.replace("inner/affordability_ratio", halved_ratio)
    s.resume()
    expected = flow(disposable_income, flow(halved_ratio.named("affordability_ratio"), headroom, name="inner"))
    assert s.output().equals(expected.run(FRAME))


def is_long(requested_term: float) -> bool:
    return requested_term > 60.0


length_caps = branch(is_long, cap_at_54, cap_at_48, modifies=["term_cap"], name="by_length")
by_length = flow(term_cap, length_caps, instalment_months)


@pytest.mark.parametrize("mode", MODES)
def test_replace_a_branch_arm(mode):
    s = by_length.session(TERMS, engine=mode)
    s.resume()
    s.replace("by_length/cap_at_48", step(term_cap, name="cap_at_48", output="term_cap"))
    s.resume()
    assert s.output()["instalment_months"].to_list() == [54.0, 50.0, 54.0]


@frame_step(reads=["term_cap"], writes=["term_cap"])
def cap_at_30(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("term_cap").clip(upper_bound=30.0))


# Fused runs term_cap with the step after it, and the branch, each as one kernel that keeps its inner values.
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("path", "new", "expected"), [
    ("cap_at_48", None, [54.0, 48.0, 54.0]),
    ("by_length/cap_at_48", cap_at_30, [48.0, 30.0, 48.0]),
])
def test_an_edit_reruns_upstream_steps_whose_values_a_fused_kernel_never_stored(mode, path, new, expected):
    s = flow(term_cap, cap_at_48, length_caps, instalment_months).session(TERMS, engine=mode)
    s.resume()
    s.delete(path) if new is None else s.replace(path, new)
    s.resume()
    assert s.output()["instalment_months"].to_list() == expected


def doubled(weight: float) -> float:
    return weight * 2.0


@step(output="doubled")
def tripled(weight: float) -> float:
    return weight * 3.0


def total(requested_term: float) -> float:
    return requested_term + 1.0


@step(output="total")
def total_plus_100(requested_term: float) -> float:
    return requested_term + 100.0


in_items = flow(each("items", flow(doubled, name="item"), name="items"), total, name="p")
ITEMS = TERMS.with_columns(items=pl.Series([[{"weight": 1.0}], [{"weight": 2.0}, {"weight": 3.0}], []]))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("pause", "path", "new", "expected"), [
    ("p/items", "p/total", total_plus_100,
     flow(each("items", flow(doubled, name="item"), name="items"), total_plus_100.named("total"), name="p")),
    ("p/total", "p/total", total_plus_100,
     flow(each("items", flow(doubled, name="item"), name="items"), total_plus_100.named("total"), name="p")),
    ("p/items", "p/items/item/doubled", tripled,
     flow(each("items", flow(tripled.named("doubled"), name="item"), name="items"), total, name="p")),
])
def test_edits_after_and_inside_an_each_rerun_from_the_edit(mode, pause, path, new, expected):
    s = in_items.session(ITEMS, engine=mode)
    s.break_at(pause)
    s.resume()
    if pause == "p/items":
        s.step()   # paused just after the each
    s.clear_break(pause)
    s.replace(path, new)
    s.resume()
    assert s.output().equals(expected.run(ITEMS))


def scale(x: float, factor: float) -> float:
    return x * factor


class Scaled(ConfigurableStep):
    column: str
    factor: Value[float] = 1.0

    def to_ir(self, ctx):
        return ctx.call(self, scale, inputs={"x": self.column}, values={"factor": self.factor})


def test_replace_a_config_step_with_an_edited_config():
    config = Scaled(name="scaled", column="disposable_income", factor=2.0)
    s = flow(disposable_income, config).session(FRAME)
    s.resume()
    s.replace("scaled", config.model_copy(update={"factor": 3.0}))
    s.resume()
    assert s.output()["scaled"].to_list() == [18300.0, 7800.0, 27000.0]


def less_two(affordability_ratio: float) -> float:
    return affordability_ratio - 2.0


# Fused runs this pipeline as one kernel, whose inner values can't be set.
@pytest.mark.parametrize("mode", ["interpreted", "stepped"])
def test_overrides_upstream_of_the_edit_survive(mode):
    s = pipeline.session(FRAME, engine=mode)
    s.break_at("headroom")
    s.resume()
    s.set("affordability_ratio", 3.0)
    s.resume()
    s.replace("headroom", step(less_two, output="headroom"))
    s.resume()
    assert s.output()["headroom"].to_list() == [1.0, 1.0, 1.0]
    assert [v.producer for v in s.state.versions("affordability_ratio@*")][-1] == "override@headroom"


def test_an_edit_recompiles_only_what_changed():
    edited.session(FRAME, engine="stepped").resume()        # compiles halved_ratio's kernel
    s = pipeline.session(FRAME, engine="stepped")
    s.resume()
    with no_recompile():
        s.replace("affordability_ratio", halved_ratio)
        s.resume()
    assert s.output().equals(edited.run(FRAME))


def test_edit_events_round_trip_as_json():
    s = pipeline.session(FRAME)
    s.resume()
    s.replace("affordability_ratio", halved_ratio)
    s.delete("headroom")
    s.resume()
    assert Edited("delete", "headroom") in s.events
    assert [EVENT.validate_json(EVENT.dump_json(e)) for e in s.events] == s.events
    assert "headroom" not in s.output().columns


def test_an_edit_inside_optimise_names_the_step_to_replace_and_replacing_it_works():
    from decikit.pipeline.steps import optimise

    @step(output="count")
    def bundles(n: int) -> int:
        return n

    @step(output="score")
    def margin(index: int, n: int) -> float:
        return float(index * (n - index))

    @step(output="score")
    def last(index: int, n: int) -> float:
        return float(index)

    order = flow(optimise(bundles, margin, max_candidates=8, name="best"), name="order")
    df = pl.DataFrame({"n": [3, 5]})
    s = order.session(df)
    s.resume()
    with pytest.raises(KeyError, match="'order/best' builds it, so replace 'order/best'"):
        s.replace("order/best/search/body/margin", last)
    s.replace("order/best", optimise(bundles, last, max_candidates=8, name="best"))
    s.resume()
    assert s.output()["best_index"].to_list() == [3, 5]


class Register:
    rate = 2.0


REGISTER = Register()


@allow_fallback
@step(output="headroom")
def from_register(affordability_ratio: float) -> float:
    return affordability_ratio * REGISTER.rate


def test_a_strict_session_refuses_in_an_edit_what_compile_refuses():
    engine = SteppedEngine(strict_compile=True)
    kept = flow(affordability_ratio, headroom)
    message = "headroom reads Register `REGISTER`"
    with pytest.raises(EngineError, match=message):
        flow(affordability_ratio, from_register.named("headroom")).compile(engine)
    s = kept.compile(engine).session(pl.DataFrame({"disposable_income": [100.0], "instalment": [50.0]}))
    s.resume()
    with pytest.raises(EngineError, match=message):
        s.replace("headroom", from_register)
    assert s.output()["headroom"].to_list() == [1.0]


def test_an_edit_warns_about_the_hidden_state_it_brings_in():
    s = flow(affordability_ratio, headroom).session(pl.DataFrame({"disposable_income": [100.0], "instalment": [50.0]}))
    s.resume()
    with pytest.warns(HiddenStateWarning, match="headroom reads Register `REGISTER`"):
        s.replace("headroom", from_register)
    s.resume()
    assert s.output()["headroom"].to_list() == [4.0]


def test_reloading_keeps_a_frame_step_that_names_polars_col():
    def built(bump):
        @frame_step(reads=["income"], writes=["debt"])
        def debt(df: pl.DataFrame) -> pl.DataFrame:
            return df.with_columns((col("income") * 2.0).alias("debt"))

        def after(debt: float) -> float:
            return debt + bump

        return flow(debt, after, name="p")

    s = built(1.0).session(pl.DataFrame({"income": [10.0]}))
    s.resume()
    kept = s.state.read(s.state.versions("debt")[0])[0]
    s.reload(built(2.0))
    s.resume()
    assert s.output()["after"].to_list() == [22.0]
    assert s.state.read(s.state.versions("debt")[0])[0] is kept
