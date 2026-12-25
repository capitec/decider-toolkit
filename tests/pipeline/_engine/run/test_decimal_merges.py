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


@step(output="fee")
def triple(amount: Currency) -> Currency:
    return amount * 3


@step(output="fee")
def bare(whole):
    return whole


@frame_step(reads=["whole"], writes=["fee"])
def loaded(df):
    return df.with_columns(fee=pl.col("whole"))


@step(output="i")
def tick(i: int) -> int:
    return i + 1


def inner_arm(sub: int) -> int:
    return sub


def more(i: int, sub: int) -> bool:
    return i < sub


def repeat(*body):
    return loop(more, flow(*body, tick, name="body"), carries=["fee", "i"], max_iterations=3, name="l")


# Row by row: the outer arm's 3 * amount, the undeclared 101, the inner arm's (or the loop's) 2 * amount.
NESTED = pl.DataFrame({"kind": [0, 1, 1], "sub": [0, 0, 1], "i": 0, "whole": 101, "amount": [D("4.00")] * 3},
                      schema_overrides={"amount": pl.Decimal(18, 2)})
UNDECLARED = pytest.mark.parametrize("undeclared", [loaded, bare], ids=["frame step", "no annotation"])


@pytest.mark.parametrize("engine", ENGINES)
@UNDECLARED
def test_a_decimal_arm_after_an_undeclared_one_is_the_amount(engine, undeclared):
    p = flow(branch(inner_arm, undeclared, fee, modifies=["fee"], name="b"), name="p")
    check(p, engine, [D(101), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@UNDECLARED
def test_a_decimal_arm_after_an_undeclared_one_is_the_amount_after_a_branch_around_it(engine, undeclared):
    inner = branch(inner_arm, undeclared, fee, modifies=["fee"], name="in")
    check(flow(branch(arm, triple, inner, modifies=["fee"], name="out"), name="p"), engine, [D(12), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@UNDECLARED
def test_a_decimal_arm_after_an_undeclared_one_is_the_amount_a_later_branch_keeps(engine, undeclared):
    p = flow(branch(inner_arm, undeclared, fee, modifies=["fee"], name="in"),
             branch(arm, triple, skip, modifies=["fee"], name="out"), name="p")
    check(p, engine, [D(12), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@UNDECLARED
def test_a_decimal_a_loop_writes_over_an_undeclared_start_is_the_amount(engine, undeclared):
    check(flow(undeclared, repeat(fee), name="p"), engine, [D(101), D(101), D(8)], NESTED)
    p = flow(undeclared, repeat(fee), branch(arm, triple, skip, modifies=["fee"], name="out"), name="p")
    check(p, engine, [D(12), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
def test_an_undeclared_amount_an_arm_or_a_loop_writes_over_a_decimal_is_the_amount(engine):
    kept = branch(inner_arm, bare, skip, modifies=["fee"], name="b")
    check(flow(triple, kept, name="p"), engine, [D(101), D(101), D(12)], NESTED)
    check(flow(triple, repeat(bare), name="p"), engine, [D(12), D(12), D(101)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@UNDECLARED
def test_a_decimal_emitted_after_an_undeclared_value_is_the_amount(engine, undeclared):
    arms = [flow(x, skip, name=n).emit("fee") for x, n in ((undeclared, "a"), (fee, "b"))]
    check(flow(branch(inner_arm, *arms, modifies=["note"], name="b"), name="p"), engine, [D(101), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@UNDECLARED
def test_a_step_reads_the_amount_merged_from_an_undeclared_and_a_decimal_arm(engine, undeclared):
    @step(output="twice")
    def twice(fee: Currency) -> Currency:
        return fee * 2

    p = flow(branch(inner_arm, undeclared, fee, modifies=["fee"], name="b"), twice, name="p")
    check(p, engine, [D(202), D(202), D(16)], NESTED, "twice")


@pytest.mark.parametrize("engine", ENGINES[:3])   # the polars engine outputs no `name@path`
@UNDECLARED
def test_a_loop_carries_the_scale_its_body_writes_whatever_a_later_step_writes(engine, undeclared):
    @step(output="fee")
    def cents(kind: int) -> Decimal[18, 2]:
        return kind

    p = flow(undeclared, repeat(fee), cents, name="p").emit("fee@l")
    check(p, engine, [D(101), D(101), D(8)], NESTED, "fee@l")
    check(p, engine, [D(0), D(1), D(1)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_loop_whose_body_leaves_an_undeclared_value_keeps_its_digits(engine):
    @step(output="fee")
    def share(whole):
        return whole / 1024

    p = flow(bare, repeat(fee, share), name="p").compile(engine)
    assert p.run(NESTED)["fee"].to_list() == [101, 101, 101 / 1024]
    assert [p.run(row)["fee"] for row in NESTED.to_dicts()] == [101, 101, 101 / 1024]


@step(output="seen")
def undeclared_reader(fee):
    return fee * 1


@frame_step(reads=["fee"], writes=["seen"])
def frame_reader(df):
    return df.with_columns(seen=pl.col("fee").cast(pl.Float64))


@step(output="fee")
def add_one(fee: Currency) -> Currency:
    return fee + 1


@step(output="twice")
def twice(fee: Currency) -> Currency:
    return fee * 2


# An input column 'fee' that something undeclared reads before a Currency step does.
COLUMN = pytest.mark.parametrize("fee", [pl.Series("fee", [8, 8, 8]), pl.Series("fee", [D("8.00")] * 3, pl.Decimal(18, 2))],
                                 ids=["int", "decimal"])
READER = pytest.mark.parametrize("reader", [undeclared_reader, frame_reader], ids=["no annotation", "frame step"])


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
@READER
def test_a_money_column_read_undeclared_before_an_arm_rewrites_it_is_the_amount(engine, fee, reader):
    frame = NESTED.with_columns(fee)
    exe = flow(branch(inner_arm, reader, add_one, modifies=["fee"], name="b"), twice, name="p").compile(engine)
    assert exe.run(frame)["fee"].to_list() == [D(8), D(8), D(9)]
    assert exe.run(frame)["twice"].to_list() == [D(16), D(16), D(18)]
    assert [exe.run(row)["twice"] for row in frame.to_dicts()] == [D(16), D(16), D(18)]


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
@READER
def test_a_money_column_read_undeclared_before_a_loop_carries_it_is_the_amount(engine, fee, reader):
    frame = NESTED.with_columns(fee)
    exe = flow(branch(arm, reader, repeat(add_one), modifies=["fee"], name="b"), twice, name="p").compile(engine)
    assert exe.run(frame)["fee"].to_list() == [D(8), D(8), D(9)]
    assert [exe.run(row)["twice"] for row in frame.to_dicts()] == [D(16), D(16), D(18)]


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
def test_a_money_column_a_loop_starts_from_before_a_branch_reads_it_is_the_amount(engine, fee):
    # The frame step, the last writer of 'fee', declares no type for the loop's start.
    kept = branch(inner_arm, skip, add_one, loaded, modifies=["fee"], name="in")
    p = flow(branch(arm, repeat(triple), kept, loaded, modifies=["fee"], name="b"), twice, name="p").compile(engine)
    frame = NESTED.with_columns(fee, sub=pl.Series([0, 0, 1]))
    assert p.run(frame)["fee"].to_list() == [D(8), D(8), D(9)]
    assert [p.run(row)["twice"] for row in frame.to_dicts()] == [D(16), D(16), D(18)]


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
@READER
def test_what_an_undeclared_reader_of_a_money_column_sees_is_the_amount(engine, fee, reader):
    frame = NESTED.with_columns(fee)
    seen = flow(reader, name="look").emit("seen")
    exe = flow(branch(inner_arm, seen, add_one, modifies=["fee"], name="b"), name="p").compile(engine)
    assert [exe.run(row)["seen"] for row in frame.to_dicts()] == [8, 8, None]
    if engine != "polars":   # it types an undeclared output before it runs
        assert exe.run(frame)["seen"].to_list() == [8, 8, None]
