"""A Decimal a branch or a loop copies is the amount, beside rows nothing wrote and columns a frame step loads."""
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


def odd(kind: int) -> int:
    return kind % 2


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


def loading(expr):
    @frame_step(reads=["kind"], writes={"fee": Currency})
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
    @frame_step(reads=["fee"], writes={"total": Currency})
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
def test_a_loaded_amount_a_branch_keeps_beside_a_decimal_is_the_amount(engine, dtype, arms, want):
    expr = pl.when(pl.col("kind") != 1).then(pl.col("kind") + 100).cast(dtype)
    check(flow(loading(expr), branch(arm, *arms, modifies=["fee"], name="b"), name="p"), engine, want)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("expr", [pl.lit(3), pl.lit(3).cast(pl.Decimal(18, 2))], ids=["int", "decimal"])
def test_a_loaded_amount_beside_rows_no_arm_wrote_is_the_amount(engine, expr):
    p = flow(branch(arm, skip, fee, loading(expr), modifies=["fee"], name="b"), name="p")
    want = D("3")
    check(p, engine, [None, D("2.02"), want])
    check(p, engine, [None, want], FRAME.filter(pl.col("kind") != 1))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("expr, dtype", [(pl.lit("n/a"), "String"), (pl.lit(3.5), "Float64")], ids=["text", "float"])
def test_a_loaded_column_no_amount_is_read_from_is_an_error_naming_the_step(engine, expr, dtype):
    p = flow(loading(expr), branch(arm, skip, pass_over, fee, modifies=["fee"], name="b"), name="p")
    with pytest.raises(TypeError, match="column 'fee'") as error:
        p.compile(engine).run(FRAME)
    assert error.value.__notes__ == [f"frame step p/load declares 'fee' as Currency but returned {dtype}"]


@step(output="fee")
def triple(amount: Currency) -> Currency:
    return amount * 3


@step(output="fee")
def bare(whole: Currency) -> Currency:
    return whole


@frame_step(reads={"whole": int}, writes={"fee": Currency})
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


@step(output="fee")
def flat_fee(kind: int) -> Currency:
    return 3


@step(output="read_fee")
def reads_fee(fee: Currency | None) -> Currency | None:
    return fee


def emitting(*steps, name):
    return flow(*steps, name=name).emit("fee")


CAME = [D("5.00"), None, D("7.25")]   # the fee column of each row; an arm that computes the fee makes it 3


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("keep", [(skip,), (skip, reads_fee)], ids=["unread", "read"])
@pytest.mark.parametrize("order, want", [
    (("keep", "write", "none"), [CAME[0], D(3), None]),
    (("write", "keep", "none"), [D(3), None, None]),
    (("none", "keep", "write"), [None, None, D(3)]),
    (("keep", "keep", "write"), [CAME[0], None, D(3)]),
    (("write", "none", "keep"), [D(3), None, CAME[2]]),
    (("none", "none", "nested"), [None, None, CAME[2]]),
    (("nested", "write", "none"), [CAME[0], D(3), None]),
], ids=str)
def test_an_input_amount_an_arm_emits_beside_one_another_arm_computes_is_the_amount(engine, keep, order, want):
    def arm_of(kind, name):
        if kind == "none":
            return flow(pass_over, name=name)
        if kind == "write":
            return emitting(flat_fee, pass_over, name=name)
        if kind == "keep":
            return emitting(*keep, name=name)
        # Its first arm, which emits the column, takes the rows of kinds 0 and 2.
        return flow(branch(odd, emitting(*keep, name="k"), emitting(flat_fee, pass_over, name="w"), modifies=["note"], name="in"),
                    name=name)

    arms = [arm_of(kind, f"arm{i}") for i, kind in enumerate(order)]
    frame = FRAME.select("kind", fee=pl.Series(CAME, dtype=pl.Decimal(18, 2)))
    check(flow(branch(arm, *arms, modifies=["note"], name="b"), name="p"), engine, want, frame)


# Row by row: the outer arm's 3 * amount, the other writer's 101, the inner arm's (or the loop's) 2 * amount.
NESTED = pl.DataFrame({"kind": [0, 1, 1], "sub": [0, 0, 1], "i": 0, "whole": 101, "amount": [D("4.00")] * 3},
                      schema_overrides={"amount": pl.Decimal(18, 2)})
OTHER = pytest.mark.parametrize("other", [loaded, bare], ids=["frame step", "step"])


@pytest.mark.parametrize("engine", ENGINES)
@OTHER
def test_a_decimal_arm_after_another_writers_is_the_amount(engine, other):
    p = flow(branch(inner_arm, other, fee, modifies=["fee"], name="b"), name="p")
    check(p, engine, [D(101), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@OTHER
def test_a_decimal_arm_after_another_writers_is_the_amount_after_a_branch_around_it(engine, other):
    inner = branch(inner_arm, other, fee, modifies=["fee"], name="in")
    check(flow(branch(arm, triple, inner, modifies=["fee"], name="out"), name="p"), engine, [D(12), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@OTHER
def test_a_decimal_arm_after_another_writers_is_the_amount_a_later_branch_keeps(engine, other):
    p = flow(branch(inner_arm, other, fee, modifies=["fee"], name="in"),
             branch(arm, triple, skip, modifies=["fee"], name="out"), name="p")
    check(p, engine, [D(12), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@OTHER
def test_a_decimal_a_loop_writes_over_another_writers_start_is_the_amount(engine, other):
    check(flow(other, repeat(fee), name="p"), engine, [D(101), D(101), D(8)], NESTED)
    p = flow(other, repeat(fee), branch(arm, triple, skip, modifies=["fee"], name="out"), name="p")
    check(p, engine, [D(12), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
def test_another_amount_an_arm_or_a_loop_writes_over_a_decimal_is_the_amount(engine):
    kept = branch(inner_arm, bare, skip, modifies=["fee"], name="b")
    check(flow(triple, kept, name="p"), engine, [D(101), D(101), D(12)], NESTED)
    check(flow(triple, repeat(bare), name="p"), engine, [D(12), D(12), D(101)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@OTHER
def test_a_decimal_emitted_after_another_writer_is_the_amount(engine, other):
    arms = [flow(x, skip, name=n).emit("fee") for x, n in ((other, "a"), (fee, "b"))]
    check(flow(branch(inner_arm, *arms, modifies=["note"], name="b"), name="p"), engine, [D(101), D(101), D(8)], NESTED)


@pytest.mark.parametrize("engine", ENGINES)
@OTHER
def test_a_step_reads_the_amount_merged_from_another_writers_and_a_decimal_arm(engine, other):
    @step(output="twice")
    def twice(fee: Currency) -> Currency:
        return fee * 2

    p = flow(branch(inner_arm, other, fee, modifies=["fee"], name="b"), twice, name="p")
    check(p, engine, [D(202), D(202), D(16)], NESTED, "twice")


@pytest.mark.parametrize("engine", ENGINES[:3])   # the polars engine outputs no `name@path`
@OTHER
def test_a_loop_carries_the_scale_its_body_writes_whatever_a_later_step_writes(engine, other):
    @step(output="fee")
    def cents(kind: int) -> Decimal[18, 2]:
        return kind

    p = flow(other, repeat(fee), cents, name="p").emit("fee@l")
    check(p, engine, [D(101), D(101), D(8)], NESTED, "fee@l")
    check(p, engine, [D(0), D(1), D(1)], NESTED)


@step(output="seen")
def step_reader(fee: Currency) -> Currency:
    return fee * 1


@frame_step(reads=["fee"], writes={"seen": float})
def frame_reader(df):
    return df.with_columns(seen=pl.col("fee").cast(pl.Float64))


@step(output="fee")
def add_one(fee: Currency) -> Currency:
    return fee + 1


@step(output="twice")
def twice(fee: Currency) -> Currency:
    return fee * 2


# An input column 'fee' that a frame step, naming it without a type, or a step reads before an arm rewrites it.
COLUMN = pytest.mark.parametrize("fee", [pl.Series("fee", [8, 8, 8]), pl.Series("fee", [D("8.00")] * 3, pl.Decimal(18, 2))],
                                 ids=["int", "decimal"])
READER = pytest.mark.parametrize("reader", [step_reader, frame_reader], ids=["step", "frame step"])


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
@READER
def test_a_money_column_read_before_an_arm_rewrites_it_is_the_amount(engine, fee, reader):
    frame = NESTED.with_columns(fee)
    exe = flow(branch(inner_arm, reader, add_one, modifies=["fee"], name="b"), twice, name="p").compile(engine)
    assert exe.run(frame)["fee"].to_list() == [D(8), D(8), D(9)]
    assert exe.run(frame)["twice"].to_list() == [D(16), D(16), D(18)]
    assert [exe.run(row)["twice"] for row in frame.to_dicts()] == [D(16), D(16), D(18)]


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
@READER
def test_a_money_column_read_before_a_loop_carries_it_is_the_amount(engine, fee, reader):
    frame = NESTED.with_columns(fee)
    exe = flow(branch(arm, reader, repeat(add_one), modifies=["fee"], name="b"), twice, name="p").compile(engine)
    assert exe.run(frame)["fee"].to_list() == [D(8), D(8), D(9)]
    assert [exe.run(row)["twice"] for row in frame.to_dicts()] == [D(16), D(16), D(18)]


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
def test_a_money_column_a_loop_starts_from_before_a_branch_reads_it_is_the_amount(engine, fee):
    kept = branch(inner_arm, skip, add_one, loaded, modifies=["fee"], name="in")
    p = flow(branch(arm, repeat(triple), kept, loaded, modifies=["fee"], name="b"), twice, name="p").compile(engine)
    frame = NESTED.with_columns(fee, sub=pl.Series([0, 0, 1]))
    assert p.run(frame)["fee"].to_list() == [D(8), D(8), D(9)]
    assert [p.run(row)["twice"] for row in frame.to_dicts()] == [D(16), D(16), D(18)]


@pytest.mark.parametrize("engine", ENGINES)
@COLUMN
@READER
def test_what_a_reader_of_a_money_column_sees_is_the_amount(engine, fee, reader):
    frame = NESTED.with_columns(fee)
    seen = flow(reader, name="look").emit("seen")
    exe = flow(branch(inner_arm, seen, add_one, modifies=["fee"], name="b"), name="p").compile(engine)
    assert [exe.run(row)["seen"] for row in frame.to_dicts()] == [8, 8, None]
    assert exe.run(frame)["seen"].to_list() == [8, 8, None]
