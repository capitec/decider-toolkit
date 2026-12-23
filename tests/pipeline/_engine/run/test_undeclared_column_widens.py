"""A loop start or a kept branch value of undeclared type: what the body or an arm writes is stored whole."""
import polars as pl
import pytest

from decikit.pipeline import branch, flow, frame_step, loop, step

ENGINES = ("interpreted", "stepped", "fused", "polars")
NUMBA_ENGINES = ("interpreted", "stepped", "fused")
FRAME = pl.DataFrame({"base": [101, 120, 3]})


def undeclared(dtype):
    @frame_step(reads=["base"], writes=["balance"])
    def load(df):
        return df.with_columns(balance=pl.col("base").cast(dtype))
    return load


def owing(balance: float) -> bool:
    return balance > 50


@step(output="balance")
def pay(balance: float) -> float:
    return balance * 0.75


def growing(balance: int) -> bool:
    return balance < 400


@step(output="balance")
def double(balance: int) -> int:
    return balance * 2


def small(base: int) -> bool:
    return base <= 110


def note(base: int) -> int:
    return base


@step(output="balance")
def negative(balance: int) -> int:
    return -balance


def results(pipeline, engine, frame=FRAME):
    return pipeline.compile(engine).run(frame)["balance"].to_list()


def paid(balance):
    while balance > 50:
        balance *= 0.75
    return balance


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dtype", [pl.Int64, pl.Int8, pl.UInt64, pl.Float32])
def test_a_loop_keeps_the_fractions_its_body_writes(engine, dtype):
    p = flow(undeclared(dtype), loop(owing, pay, carries=["balance"], max_iterations=10, name="l"), name="p")
    want = [paid(b) for b in FRAME["base"]]
    assert results(p, engine) == want
    assert [p.compile(engine).run({"base": b})["balance"] for b in FRAME["base"]] == want


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dtype", [pl.Int8, pl.UInt8])
def test_a_loop_keeps_ints_beyond_its_starting_columns_range(engine, dtype):
    p = flow(undeclared(dtype), loop(growing, double, carries=["balance"], max_iterations=10, name="l"), name="p")
    assert results(p, engine) == [404, 480, 768]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("arms", [(note, pay), (pay, note)])
def test_a_branch_keeps_the_fractions_an_arm_writes_beside_the_kept_ints(engine, arms):
    p = flow(undeclared(pl.Int64), branch(small, *arms, modifies=["balance"], name="b"), name="p")
    assert results(p, engine) == ([101, 90.0, 3] if arms[0] is note else [75.75, 120, 2.25])


@pytest.mark.parametrize("engine", NUMBA_ENGINES)
def test_a_branch_keeps_a_negative_int_beside_uint64_values_no_float_holds(engine):
    big = 2**63 + 5

    @frame_step(reads=["base"], writes=["balance"])
    def load(df):
        return df.with_columns(balance=pl.Series([big, 120, 3], dtype=pl.UInt64))

    p = flow(load, branch(small, note, negative, modifies=["balance"], name="b"), name="p")
    state, params = (exe := p.compile(engine)).prepare(FRAME)
    for _ in exe.runner.iterate(exe.plan, state, params):
        pass
    assert state.read(exe.plan.outputs["balance"])[0].tolist() == [big, -120, 3]


@pytest.mark.parametrize("engine", NUMBA_ENGINES)
def test_a_branch_over_an_input_column_no_reader_types_keeps_the_fractions(engine):
    @step(output="balance")
    def cut(balance):
        return balance * 0.5

    p = flow(branch(small, note, cut, modifies=["balance"], name="b"), name="p")
    assert results(p, engine, FRAME.with_columns(balance=pl.Series([7, 7, 7]))) == [7, 3.5, 7]


@frame_step(reads=["balance"], writes=["balance"])
def step_down(df):
    whole = df.height and df["balance"].max() > 119
    return df.with_columns(balance=pl.col("balance") - (1 if whole else 0.25))


STEPPING_DOWN = flow(undeclared(pl.Int64), loop(owing, step_down, carries=["balance"], max_iterations=3, name="l"),
                     name="p")


@pytest.mark.parametrize("engine", NUMBA_ENGINES)
def test_a_frame_step_in_a_loop_may_return_floats_after_ints(engine):
    assert results(STEPPING_DOWN, engine, pl.DataFrame({"base": [120]})) == [118.5]


def test_the_polars_engine_refuses_a_fraction_in_a_column_it_had_to_type_as_int():
    with pytest.raises(pl.exceptions.ComputeError, match='"balance": Float64'):
        results(STEPPING_DOWN, "polars", pl.DataFrame({"base": [120]}))


@pytest.mark.parametrize("engine", ENGINES)
def test_whole_floats_over_an_int_column_leave_it_an_int_for_its_int_readers(engine):
    @step(output="balance")
    def tick(balance):
        return balance + 1

    @step(output="low_bits")
    def low_bits(balance: int) -> int:
        return balance & 3

    counter = loop(lambda balance: balance < 10, tick, carries=["balance"], max_iterations=20, name="l")
    out = flow(counter, low_bits, name="p").compile(engine).run(pl.DataFrame({"balance": [1, 7, 20]}))
    assert out["balance"].to_list() == [10, 10, 20] and out["low_bits"].to_list() == [2, 2, 0]
    assert out["balance"].dtype == pl.Int64
