"""A Decimal a branch or a loop copies is the amount, beside rows nothing wrote and values nothing declares."""
import decimal as stdlib

import polars as pl
import pytest

from decikit.pipeline import branch, each, flow, frame_step, loop, step
from decikit.types import Currency, Decimal

ENGINES = ("interpreted", "stepped", "fused", "polars")
D = stdlib.Decimal
FRAME = pl.DataFrame({"kind": [0, 1, 2], "amount": [D("5.00"), D("1.01"), D("7.25")]},
                     schema={"kind": pl.Int64, "amount": pl.Decimal(18, 2)})


def arm(kind: int) -> int:
    return kind


@step(output="fee")
def fee(amount: Currency) -> Currency:
    return amount * 2


@step(output="fee")
def no_fee() -> Currency | None:
    return None


@step(output="note")
def skip() -> int:
    return 1


@step(output="note")
def pass_over() -> int:
    return 2


def undeclared(expr):
    @frame_step(reads=["kind"], writes=["fee"])
    def load(df):
        return df.with_columns(fee=expr)
    return load


def check(pipeline, engine, want, frame=FRAME, name="fee"):
    exe = pipeline.compile(engine)
    out = exe.run(frame)[name]
    assert isinstance(out.dtype, pl.Decimal) and out.to_list() == want
    assert [exe.run(row)[name] for row in frame.to_dicts()] == want


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("arms, want", [
    ((skip, pass_over, fee), [None, None, D("14.50")]),
    ((skip, fee, pass_over), [None, D("2.02"), None]),
    ((fee, skip, pass_over), [D("10.00"), None, None]),
    ((skip, no_fee, fee), [None, None, D("14.50")]),
    ((no_fee, skip, fee), [None, None, D("14.50")]),
], ids=["last", "middle", "first", "after a null", "after a null and a skip"])
def test_a_decimal_one_arm_writes_is_the_amount_whichever_arm_comes_first(engine, arms, want):
    check(flow(branch(arm, *arms, modifies=["fee"], name="b"), name="p"), engine, want)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_decimal_only_the_later_arms_emit_is_the_amount(engine):
    @step(output="total")
    def total(fee: Currency) -> Currency:
        return fee + 1

    @step(output="total")
    def flat(kind: int) -> Currency:
        return 3

    @step(output="fee")
    def triple_fee(amount: Currency) -> Currency:
        return amount * 3

    arms = flat, flow(fee, total, name="two").emit("fee"), flow(triple_fee, total, name="three").emit("fee")
    check(flow(branch(arm, *arms, modifies=["total"], name="b"), name="p"), engine, [None, D("2.02"), D("21.75")])


@pytest.mark.parametrize("engine", ENGINES)
def test_a_frame_step_reads_the_amount_a_later_arm_wrote(engine):
    @frame_step(reads=["fee"], writes={"total": pl.Decimal(38, 4)})
    def total(df):
        return df.with_columns(total=pl.col("fee").sum())

    p = flow(branch(arm, skip, pass_over, fee, modifies=["fee"], name="b"), total, name="p")
    assert p.compile(engine).run(FRAME)["total"].to_list() == [D("14.50")] * 3


@pytest.mark.parametrize("engine", ENGINES)
def test_a_decimal_a_loop_starts_without_is_the_amount_beside_rows_that_never_iterate(engine):
    @step(output="cents")
    def cents(amount: Decimal[18, 2]) -> Decimal[18, 2]:
        return amount * 2

    @step(output="i")
    def tick(i: int) -> int:
        return i + 1

    def more(i: int, kind: int) -> bool:
        return i < kind

    p = flow(loop(more, flow(cents, tick, name="body"), carries=["cents", "i"], max_iterations=3, name="l"), name="p")
    check(p, engine, [None, D("2.02"), D("14.50")], FRAME.with_columns(i=0), "cents")


@pytest.mark.parametrize("engine", ENGINES[:3])   # the polars engine refuses a Decimal gathered into an item
@pytest.mark.parametrize("rows", [2, 1500])   # 1500: past the size where polars explodes the items
def test_a_decimal_a_later_arm_writes_inside_each_item_is_the_amount(engine, rows):
    dtype = pl.List(pl.Struct({"kind": pl.Int64, "amount": pl.Decimal(18, 2)}))
    frame = pl.DataFrame({"lines": pl.Series([FRAME.to_dicts()] * rows, dtype=dtype)})
    body = flow(branch(arm, skip, pass_over, fee, modifies=["fee"], name="b"), name="body")
    out = flow(each("lines", body, name="e"), name="p").compile(engine).run(frame)["lines"]
    assert [[x["fee"] for x in row] for row in out.to_list()] == [[None, None, D("14.50")]] * rows


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dtype", [pl.Int64, pl.Decimal(18, 2)], ids=["int", "decimal"])
@pytest.mark.parametrize("arms, want", [
    ((skip, pass_over, fee), [D("100"), None, D("14.50")]),
    ((fee, skip, pass_over), [D("10.00"), None, D("102")]),
], ids=["kept first", "kept last"])
def test_an_undeclared_amount_a_branch_keeps_beside_a_decimal_is_the_amount(engine, dtype, arms, want):
    expr = pl.when(pl.col("kind") != 1).then(pl.col("kind") + 100).cast(dtype)
    check(flow(undeclared(expr), branch(arm, *arms, modifies=["fee"], name="b"), name="p"), engine, want)


@pytest.mark.parametrize("engine", ENGINES[:3])   # the polars engine types an undeclared output before it runs
@pytest.mark.parametrize("expr", [pl.lit(3), pl.lit(3.0), pl.lit(3).cast(pl.Decimal(18, 2))], ids=["int", "float", "decimal"])
def test_an_undeclared_amount_beside_rows_no_arm_wrote_is_the_amount(engine, expr):
    p = flow(branch(arm, skip, fee, undeclared(expr), modifies=["fee"], name="b"), name="p")
    want = D("3")
    check(p, engine, [None, D("2.02"), want])
    check(p, engine, [None, want], FRAME.filter(pl.col("kind") != 1))


@pytest.mark.parametrize("engine", ENGINES[:3])   # the polars engine refuses the column before the branch
def test_an_undeclared_value_no_decimal_can_be_is_an_error_naming_the_branch_and_its_writer(engine):
    p = flow(undeclared(pl.lit("n/a")), branch(arm, skip, pass_over, fee, modifies=["fee"], name="b"), name="p")
    with pytest.raises(ValueError, match="not a number: 'n/a'") as error:
        p.compile(engine).run(FRAME)
    assert error.value.__notes__ == ["in p/b, storing the 'fee' of p/load as a Decimal"]
