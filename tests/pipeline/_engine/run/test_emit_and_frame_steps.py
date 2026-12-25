"""An emitted name that a later frame step of unknown outputs may rewrite."""
from decimal import Decimal

import polars as pl
import pytest

from decikit.lab.testing import assert_equivalent
from decikit.pipeline import branch, each, flow, frame_step, loop, step
from decikit.types import Currency

FRAME = pl.DataFrame({"income": [1000.0, 9000.0]})


@step(output="limit")
def base_limit(income: float) -> float:
    return income * 2


@step(output="limit")
def fee(limit: float) -> float:
    return limit - 100


@frame_step
def cap(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(limit=pl.min_horizontal("limit", pl.lit(5000.0)))


@frame_step
def cap_again(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(limit=pl.min_horizontal("limit", pl.lit(3000.0)))


@frame_step
def flat(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(limit=pl.lit(700.0))


@frame_step
def tag(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(source=pl.lit("batch"))


@frame_step
def without_limit(df: pl.DataFrame) -> pl.DataFrame:
    return df.drop("limit")


def emitting(*steps, name="start"):
    return flow(*steps, name=name).emit("limit")


def rich(income: float) -> bool:
    return income > 5000


@step(output="limit")
def promo(income: float) -> float:
    return income * 10


@step(output="points")
def points(income: float) -> float:
    return income / 10


@step(output="points")
def limit_points(limit: float) -> float:
    return limit / 10


@step(output="points")
def one_more(points: float) -> float:
    return points + 1


def few(points: float) -> bool:
    return points < 102


@pytest.mark.parametrize("steps, limits", [
    pytest.param([emitting(base_limit), cap], [2000.0, 5000.0], id="rewritten"),
    pytest.param([flow(emitting(base_limit), cap, name="inner"), points], [2000.0, 5000.0], id="in a nested flow"),
    pytest.param([emitting(base_limit), fee, cap], [1900.0, 5000.0], id="after another rewrite"),
    pytest.param([emitting(base_limit), cap, cap_again], [2000.0, 3000.0], id="rewritten twice"),
    pytest.param([emitting(base_limit, cap), cap_again], [2000.0, 3000.0], id="emitted after a frame step"),
    pytest.param([emitting(base_limit), without_limit, flat], [700.0, 700.0], id="dropped, then written"),
    pytest.param([emitting(base_limit), cap, fee], [1900.0, 4900.0], id="a step after it"),
    pytest.param([emitting(base_limit), tag], [2000.0, 18000.0], id="left alone"),
    pytest.param([tag, emitting(base_limit)], [2000.0, 18000.0], id="emitted later"),
    pytest.param([base_limit, branch(rich, emitting(promo, name="a"), fee, modifies=["limit"], name="br"), cap],
                 [1900.0, 5000.0], id="emitted in an arm that passes it on"),
    pytest.param([base_limit, branch(rich, emitting(promo, points, name="a"), points, modifies=["points"], name="br"),
                  tag],
                 [None, 90000.0], id="emitted in an arm that keeps it"),
    pytest.param([flat, branch(rich, emitting(promo, points, name="a"), limit_points, modifies=["points"], name="br"),
                  tag],
                 [None, 90000.0], id="emitted in an arm, and another arm reads the frame's"),
])
def test_an_emitted_name_has_the_value_the_last_frame_step_returned(steps, limits):
    out = assert_equivalent(flow(*steps, name="app"), FRAME)
    assert out["limit"].to_list() == limits


@pytest.mark.parametrize("steps, limits", [
    pytest.param([branch(rich, emitting(fee, points, name="a"), points, modifies=["points"], name="br")],
                 [None, 6900.0], id="arm"),
    pytest.param([branch(rich, emitting(promo, points, name="a"), limit_points, modifies=["points"], name="br")],
                 [None, 90000.0], id="arm beside one that reads the column"),
    pytest.param([points, loop(few, emitting(fee, one_more, name="body"), carries=["points"], max_iterations=5,
                               name="lp")],
                 [200.0, None], id="loop body"),
])
def test_an_input_column_rewritten_and_emitted_only_inside_keeps_the_emitted_value(steps, limits):
    frame = FRAME.with_columns(limit=pl.Series([300.0, 7000.0]))
    for after in ([], [tag], [tag, tag.named("tag_again")]):
        assert assert_equivalent(flow(*steps, *after, name="app"), frame)["limit"].to_list() == limits


def test_a_name_only_an_arm_wrote_is_the_frame_steps_once_it_writes_it():
    arms = branch(rich, emitting(promo, points, name="a"), points, modifies=["points"], name="br")
    out = assert_equivalent(flow(arms, flat, name="app"), FRAME)
    assert out["limit"].to_list() == [700.0, 700.0]


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
def test_an_emitted_name_the_frame_step_leaves_out_is_still_output(engine):
    out = assert_equivalent(flow(emitting(base_limit), without_limit, name="app"), FRAME, engines=[engine])
    assert out["limit"].to_list() == [2000.0, 18000.0]


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
def test_an_emit_by_path_keeps_the_value_that_step_wrote(engine):
    pipeline = flow(flow(base_limit, name="start").emit("limit", "limit@base_limit"), cap, name="app")
    out = assert_equivalent(pipeline, FRAME, engines=[engine])
    assert out["limit"].to_list() == [2000.0, 5000.0]
    assert out["limit@base_limit"].to_list() == [2000.0, 18000.0]


@step(output="limit")
def amount(income: float) -> Currency:
    return Currency(int(income))


def test_an_emitted_amount_is_the_one_the_frame_step_returned():
    @frame_step
    def cap_amount(df: pl.DataFrame) -> pl.DataFrame:
        most = pl.lit(Decimal("2000.0000"), dtype=pl.Decimal(38, 4))
        return df.with_columns(limit=pl.when(pl.col("limit") > most).then(most).otherwise(pl.col("limit")))

    pipeline = flow(emitting(amount), cap_amount, name="app")
    out = assert_equivalent(pipeline, FRAME)
    assert out["limit"].to_list() == [Decimal(1000), Decimal(2000)]
    record = pipeline.run({"income": 9000.0})["limit"]
    assert type(record) is Currency and record == Currency(2000)


@pytest.mark.parametrize("value", [pl.lit(0.5), pl.lit(Decimal("0.50")), pl.lit(Decimal(10**16) + Decimal("0.0001"))],
                         ids=["float", "other scale", "beyond a Currency"])
def test_an_emitted_amount_a_frame_step_retypes_is_returned_as_it_left_it(value):
    @frame_step
    def retype(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(limit=value)

    out = assert_equivalent(flow(emitting(amount), retype, name="app"), FRAME)
    assert out["limit"].to_list() == pl.select(value).to_series().to_list() * 2


def test_an_emitted_list_keeps_its_declared_items_when_every_row_is_empty():
    @step(output="interest")
    def interest(balance: float) -> float:
        return balance / 10

    frame = pl.DataFrame({"loans": [[], []]}, schema={"loans": pl.List(pl.Struct({"balance": pl.Float64}))})
    priced = flow(each("loans", interest, output="priced", name="price"), name="start").emit("priced")
    out = assert_equivalent(flow(priced, tag, name="app"), frame)
    assert out.schema["priced"] == pl.List(pl.Struct({"balance": pl.Float64, "interest": pl.Float64}))
