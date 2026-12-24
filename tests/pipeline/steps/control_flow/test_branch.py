"""Branches in every mode: bool and int conditions, silent arms, multi-step arms, nesting, lazy params."""
from numbers import Integral
from typing import Annotated, Any, Literal

import numpy as np
import polars as pl
import pytest

from decikit.pipeline.steps import branch, dag, each, flow, frame_step, loop, step
from decikit.pipeline._engine.params import param
from decikit.pipeline._engine import Engine, FusedEngine
from decikit.exceptions import WiringError
from decikit.lab.testing import assert_equivalent
from decikit.types import Text

MODES = ("interpreted", "stepped", "fused")


def packed(pipeline, frame, **engine_kwargs):
    """The branches and loops a fused run of `pipeline` packed into one kernel each."""
    exe = FusedEngine(**engine_kwargs).bind(pipeline)
    exe.run(frame)
    return sorted(exe.runner.packed)


@step(output="is_private_sector")
def sector_is_private(sector: Text, private: str = param("private")) -> bool:
    return sector == private


def is_private(is_private_sector: bool) -> bool:
    return is_private_sector


@step(output="term_cap")
def cap_for_private(term_cap: float, private_cap: float = param(48.0, ge=6, le=60)) -> float:
    return min(term_cap, private_cap)


@step(output="term_cap")
def cap_for_public(term_cap: float, public_cap: float = param(60.0, ge=6, le=60)) -> float:
    return min(term_cap, public_cap)


def public_noop(is_private_sector: bool) -> bool:
    return is_private_sector


@step(output="term_cap")
def cap_for_private_as_int(term_cap: float, private_cap: float = param(48.0)) -> int:
    return int(min(term_cap, private_cap))


TERM = pl.DataFrame({"sector": ["private", "public", "private"], "term_cap": [60.0, 60.0, 30.0]})


def test_both_arms_write_the_modified_value():
    rules = branch(is_private, cap_for_private, cap_for_public, modifies=["term_cap"], name="rules")
    out = assert_equivalent(flow(sector_is_private, rules), TERM)
    assert out["term_cap"].to_list() == [48.0, 60.0, 30.0]


def test_an_arm_silent_about_a_modified_name_passes_it_through():
    rules = branch(is_private, cap_for_private, public_noop, modifies=["term_cap"], name="rules")
    out = assert_equivalent(flow(sector_is_private, rules), TERM.with_columns(term_cap=pl.Series([60.0, 55.0, 30.0])))
    assert out["term_cap"].to_list() == [48.0, 55.0, 30.0]


def test_emitting_the_condition_by_path_reports_the_arm_each_row_took():
    rules = branch(band_of, band0, band1, band2, modifies=["price"], name="rules")
    pipeline = flow(rules).emit("band_of@rules/band_of")
    out = assert_equivalent(pipeline, BANDS)
    assert out["band_of@rules/band_of"].to_list() == [0, 1, 2, 1]
    # A value emitted from inside the branch keeps it out of a packed kernel.
    assert packed(pipeline, BANDS) == []


def test_arms_disagreeing_on_a_modified_type_is_an_error():
    rules = branch(is_private, cap_for_private_as_int, cap_for_public, modifies=["term_cap"], name="rules")
    with pytest.raises(WiringError, match="disagree on the type of 'term_cap'"):
        flow(sector_is_private, rules).run(TERM)


def band_of(band: int) -> int:
    return band


@step(output="price")
def price_by_band(price: float, band: int, flag: bool, bump: float = param(0.5)) -> float:
    # A tuple indexed by `band` needs a real int, and `flag` a real bool.
    return price + (10.0, 20.0, 30.0)[band] + (bump if flag else 0.0)


@step(output="price")
def band0(price: float) -> float:
    return 1.0 + 0.0 * price


@step(output="price")
def band1(price: float) -> float:
    return 2.0 + 0.0 * price


@step(output="price")
def band2(price: float) -> float:
    return 3.0 + 0.0 * price


BANDS = pl.DataFrame({"band": [0, 1, 2, 1], "flag": [True, False, True, False], "price": [0.0, 0.0, 0.0, 100.0]})


def test_an_int_condition_picks_the_arm_by_index():
    rules = branch(band_of, band0, band1, band2, modifies=["price"], name="rules")
    assert assert_equivalent(flow(rules), BANDS)["price"].to_list() == [1.0, 2.0, 3.0, 2.0]


def test_arms_receive_their_declared_types():
    rules = branch(band_of, price_by_band, band1, band2, modifies=["price"], name="rules")
    assert assert_equivalent(flow(rules), BANDS)["price"].to_list() == [10.5, 2.0, 3.0, 2.0]


@pytest.mark.parametrize("mode", MODES)
def test_an_int_condition_out_of_range_is_an_error_naming_the_branch(mode):
    rules = branch(band_of, band0, band1, modifies=["price"], name="rules")
    with pytest.raises(ValueError, match="branch rules: the condition picked arm 2 on 1 row"):
        Engine.resolve(mode)().bind(rules).run(BANDS)


type Passed = bool


def unannotated_flag(band: int):
    return band == 0


def any_flag(band: int) -> Any:
    return band == 0


def literal_flag(band: int) -> Literal[True, False]:
    return band == 0


def aliased_flag(band: int) -> Passed:
    return band == 0


def flag_or_index(band: int) -> bool | int | None:
    return band == 0


def integral_flag(band: int) -> Integral:
    return band == 0


def generic_flag[T](flag: T) -> T:
    return flag


@pytest.mark.parametrize("mode", (*MODES, "polars"))
@pytest.mark.parametrize("condition", [unannotated_flag, any_flag, literal_flag, aliased_flag, flag_or_index,
                                       integral_flag, generic_flag,
                                       step(lambda band: band == 0, name="is_first")])
def test_a_condition_that_does_not_say_bool_or_int_is_refused(mode, condition):
    # Read as an arm index, its True would run the second arm.
    rules = branch(condition, band0, band1, modifies=["price"], name="rules")
    with pytest.raises(WiringError, match=r"branch 'rules': condition '\w+' .* declare it `-> bool` .* or `-> int`"):
        flow(rules).compile(mode).run(BANDS)
    with pytest.raises(WiringError, match="declare it `-> bool`"):
        flow(branch(condition, band0, modifies=["price"], name="rules")).compile(mode)


type Nested = int | list[Nested]


def literal_index(band: int) -> Literal[0, 1, 2]:
    return band


def index_with_metadata(band: int) -> Annotated[int, True, np.arange(3)]:
    return band


def index_of_a_recursive_alias(band: int) -> Nested:
    return band


def index_of_a_bounded_type[T: int](band: T) -> T:
    return band


@pytest.mark.parametrize("condition", [literal_index, index_with_metadata, index_of_a_recursive_alias,
                                       index_of_a_bounded_type])
def test_a_type_that_only_holds_an_int_picks_the_arm_by_index(condition):
    rules = branch(condition, band0, band1, band2, modifies=["price"], name="rules")
    assert assert_equivalent(flow(rules), BANDS)["price"].to_list() == [1.0, 2.0, 3.0, 2.0]


@pytest.mark.parametrize("picks", [pl.col("band") == 0, (pl.col("band") != 0).cast(pl.Int64)], ids=["bool", "int"])
def test_a_frame_step_condition_is_read_by_its_columns_dtype(picks):
    condition = frame_step(lambda df: df.with_columns(pick=picks), name="pick", reads=["band"], writes=["pick"])
    rules = branch(condition, band0, band1, modifies=["price"], name="rules")
    assert assert_equivalent(flow(rules), BANDS)["price"].to_list() == [1.0, 2.0, 2.0, 2.0]


def optional_band(score: float | None) -> int | None:
    return None if score is None else int(score < 700)


def optional_flag(score: float | None) -> bool | None:
    return None if score is None else score >= 700


@step(output="rate")
def low_rate(base: float) -> float:
    return 0.1


@step(output="rate")
def high_rate(base: float) -> float:
    return 0.2


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("condition", [optional_band, optional_flag])
def test_a_null_condition_is_an_error_naming_the_branch(mode, condition):
    exe = Engine.resolve(mode)().bind(flow(branch(condition, low_rate, high_rate, modifies=["rate"], name="rules")))
    with pytest.raises(ValueError, match="branch rules: the condition was null on 1 row"):
        exe.run(pl.DataFrame({"score": [800.0, None], "base": [1.0, 1.0]}))
    with pytest.raises(ValueError, match="branch rules: the condition was null on 1 row"):
        exe.run({"score": None, "base": 1.0})


SCORES = pl.DataFrame({"score": [800.0, 600.0, None], "base": [1.0, 1.0, 1.0]})


def optional_three_way(score: float | None) -> int | None:
    return None if score is None else int(score < 700)


@step(output="rate")
def mid_rate(base: float) -> float:
    return 0.15


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("condition", [optional_band, optional_flag])
@pytest.mark.parametrize("null_handling, expected", [("otherwise", 0.2), ("low_rate", 0.1), ("high_rate", 0.2)])
def test_null_handling_routes_a_null_condition_to_the_chosen_arm(mode, condition, null_handling, expected):
    rules = branch(condition, low_rate, high_rate, modifies=["rate"], name="rules", null_handling=null_handling)
    exe = Engine.resolve(mode)().bind(flow(rules))
    assert exe.run(SCORES)["rate"].to_list()[2] == expected
    assert exe.run({"score": None, "base": 1.0})["rate"] == expected


@pytest.mark.parametrize("mode", MODES)
def test_null_handling_otherwise_is_the_last_arm_of_an_int_condition(mode):
    rules = branch(optional_three_way, low_rate, mid_rate, high_rate, modifies=["rate"], name="rules",
                   null_handling="otherwise")
    assert Engine.resolve(mode)().bind(flow(rules)).run(SCORES)["rate"].to_list() == [0.1, 0.15, 0.2]


@pytest.mark.parametrize("mode", MODES)
def test_null_handling_otherwise_on_a_single_arm_runs_nothing(mode):
    rules = branch(optional_flag, low_rate, modifies=["rate"], name="rules", null_handling="otherwise")
    frame = SCORES.with_columns(rate=pl.Series([9.0, 9.0, 9.0]))
    assert Engine.resolve(mode)().bind(flow(rules)).run(frame)["rate"].to_list() == [0.1, 9.0, 9.0]


def test_null_handling_names_an_unknown_arm_at_declaration():
    with pytest.raises(WiringError, match=r"branch 'rules': null_handling='nope'.*'low_rate', 'high_rate'"):
        branch(optional_flag, low_rate, high_rate, modifies=["rate"], name="rules", null_handling="nope")


@pytest.mark.parametrize("mode", MODES)
def test_null_handling_applies_inside_each_and_loop_bodies(mode):
    inner = branch(optional_flag_of_weight, light, modifies=["fee"], name="inner", null_handling="otherwise")
    exe = Engine.resolve(mode)().bind(flow(each("items", flow(inner, name="item"), name="items"), name="p"))
    out = exe.run(pl.DataFrame({"items": [[{"weight": 5.0, "fee": 9.0}, {"weight": None, "fee": 9.0}]]}))
    assert [i["fee"] for i in out["items"][0]] == [1.0, 9.0]

    body = flow(branch(optional_flag_of_n, bump, jump, modifies=["n"], name="inner", null_handling="otherwise"),
                name="body")
    counted = loop(below_three, body, carries=["n"], max_iterations=10, name="count")
    out = Engine.resolve(mode)().bind(flow(counted)).run(pl.DataFrame({"n": [0.0, 1.0]}))
    assert out["n"].to_list() == [11.0, 11.0]


def optional_flag_of_weight(weight: float | None) -> bool | None:
    return None if weight is None else weight < 10


@step(output="fee")
def light(fee: float) -> float:
    return 1.0


def optional_flag_of_n(n: float) -> bool | None:
    return None if n == 1 else True


def below_three(n: float) -> bool:
    return n < 3


@step(output="n")
def bump(n: float) -> float:
    return n + 1


@step(output="n")
def jump(n: float) -> float:
    return n + 10


def test_a_branch_needs_modifies():
    with pytest.raises(WiringError, match="needs modifies"):
        branch(is_private, cap_for_private, cap_for_public, modifies=[], name="x")


def test_a_branch_needs_a_name():
    with pytest.raises(ValueError):
        branch(is_private, cap_for_private, cap_for_public, modifies=["term_cap"], name="")


# --- multi-step arms -------------------------------------------------------------


@step(output="income_after_tax")
def after_tax(income: float, rate: float = param(0.25)) -> float:
    return income * (1.0 - rate)


@step(output="limit")
def limit_from_income(income_after_tax: float, multiple: float = param(3.0)) -> float:
    return income_after_tax * multiple


@step(output="limit")
def flat_limit(income: float) -> float:
    return 1000.0 + 0.0 * income


@step(output="band")
def band_from_limit(limit: float) -> int:
    return 2 if limit > 5000.0 else 1


@step(output="band")
def no_band(income: float) -> int:
    return 0 * int(income)


def is_employed(employed: bool) -> bool:
    return employed


EMPLOYMENT = pl.DataFrame({"income": [4000.0, 900.0, 1500.0], "employed": [True, False, True]})


@pytest.mark.parametrize("arm", [
    flow(after_tax, limit_from_income, band_from_limit, name="assessed"),
    dag(band_from_limit, limit_from_income, after_tax, name="assessed"),
], ids=["flow", "dag"])
def test_an_arm_of_several_steps_runs_them_all_on_its_rows(arm):
    fallback = flow(flat_limit, no_band, name="flat")
    rules = branch(is_employed, arm, fallback, modifies=["limit", "band"], name="rules")
    out = assert_equivalent(flow(rules), EMPLOYMENT)
    assert out["limit"].to_list() == [9000.0, 1000.0, 3375.0]
    assert out["band"].to_list() == [2, 0, 1]
    assert packed(flow(rules), EMPLOYMENT) == ["rules"]


def test_a_branch_nested_in_an_arm_packs_with_it_and_a_sibling_arm_reads_the_input():
    inner = branch(band_of, band0, band1, band2, modifies=["price"], name="inner")
    outer = branch(is_employed, inner, band0, modifies=["price"], name="outer")
    frame = BANDS.with_columns(employed=pl.Series([True, True, False, True]))
    out = assert_equivalent(flow(outer), frame)
    assert out["price"].to_list() == [1.0, 2.0, 1.0, 2.0]
    assert packed(flow(outer), frame) == ["outer", "outer/inner"]


# --- lazy params validation --------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_an_invalid_param_in_an_arm_no_row_takes_never_fails_lazily(mode):
    rules = branch(is_employed, flow(after_tax, limit_from_income, name="assessed"), flat_limit,
                   modifies=["limit"], name="rules")
    exe = Engine.resolve(mode)(params_validation="lazy").bind(flow(rules))
    everyone_unemployed = EMPLOYMENT.with_columns(employed=pl.lit(False))
    bad = {"rules": {"assessed": {"after_tax": {"rate": "not a number"}}}}
    assert exe.run(everyone_unemployed, params=bad)["limit"].to_list() == [1000.0] * 3
    assert exe.report.invalid == []
    with pytest.raises(ValueError, match="rules/assessed/after_tax"):
        exe.run(EMPLOYMENT, params=bad)


def test_lazy_validation_keeps_arms_with_params_out_of_packed_kernels():
    rules = branch(is_employed, flow(after_tax, limit_from_income, name="assessed"), flat_limit,
                   modifies=["limit"], name="rules")
    assert packed(flow(rules), EMPLOYMENT) == ["rules"]
    assert packed(flow(rules), EMPLOYMENT, params_validation="lazy") == []


# --- nulls -----------------------------------------------------------------------


def test_a_null_passed_through_a_silent_arm_stays_null_in_every_mode():
    rules = branch(is_private, cap_for_private, public_noop, modifies=["term_cap"], name="rules")
    frame = TERM.with_columns(term_cap=pl.Series([60.0, None, 30.0]))
    assert assert_equivalent(flow(sector_is_private, rules), frame)["term_cap"].to_list() == [48.0, None, 30.0]


def test_a_modified_column_missing_from_the_frame_passes_a_silent_arm_as_null():
    rules = branch(is_private, cap_for_private, public_noop, modifies=["term_cap"], name="rules")
    frame = pl.DataFrame({"sector": ["public", "public"]})
    assert assert_equivalent(flow(sector_is_private, rules), frame)["term_cap"].to_list() == [None, None]


@pytest.mark.parametrize("mode", MODES)
def test_a_null_a_taken_arm_requires_is_an_error(mode):
    rules = branch(is_private, cap_for_private, cap_for_public, modifies=["term_cap"], name="rules")
    frame = TERM.with_columns(term_cap=pl.Series([60.0, None, 30.0]))
    with pytest.raises(ValueError, match="'term_cap'.*rules/cap_for_public"):
        Engine.resolve(mode)().bind(flow(sector_is_private, rules)).run(frame)


# --- what doesn't pack -------------------------------------------------------------


def minus_two(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(limit=pl.col("income") - 2.0)


def test_a_branch_with_a_frame_step_inside_runs_unpacked_with_the_same_answers():
    rules = branch(is_employed, frame_step(minus_two, reads=["income"], writes=["limit"]), flat_limit,
                   modifies=["limit"], name="rules")
    out = assert_equivalent(flow(rules), EMPLOYMENT)
    assert out["limit"].to_list() == [3998.0, 1000.0, 1498.0]
    assert packed(flow(rules), EMPLOYMENT) == []


def test_a_branch_with_a_nullable_output_inside_runs_unpacked():
    @step(output="limit")
    def maybe(income: float) -> float | None:
        return None if income < 2000.0 else income

    rules = branch(is_employed, maybe, flat_limit, modifies=["limit"], name="rules")
    assert assert_equivalent(flow(rules), EMPLOYMENT)["limit"].to_list() == [4000.0, 1000.0, None]
    assert packed(flow(rules), EMPLOYMENT) == []


FLAGS = pl.DataFrame({"flag": [True, False, None], "base": [1.0, 1.0, 1.0]}, schema={"flag": pl.Boolean, "base": pl.Float64})


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("null_handling, expected", [("otherwise", 0.2), ("low_rate", 0.1), ("high_rate", 0.2)])
def test_null_handling_routes_a_null_in_a_column_named_condition(mode, null_handling, expected):
    rules = branch("flag", low_rate, high_rate, modifies=["rate"], name="rules", null_handling=null_handling)
    exe = Engine.resolve(mode)().bind(flow(rules))
    assert exe.run(FLAGS)["rate"].to_list() == [0.1, 0.2, expected]
    assert exe.run({"flag": None, "base": 1.0})["rate"] == expected


@pytest.mark.parametrize("mode", MODES)
def test_a_null_in_a_column_named_condition_is_an_error_naming_the_branch(mode):
    exe = Engine.resolve(mode)().bind(flow(branch("flag", low_rate, high_rate, modifies=["rate"], name="rules")))
    with pytest.raises(ValueError, match="branch rules: the condition was null on 1 row"):
        exe.run(FLAGS)


# --- relabel -----------------------------------------------------------------------


def risky(score: float) -> bool:
    return score < 500


@step(output="limit")
def halve_limit(limit: float) -> float:
    return limit / 2


@pytest.mark.parametrize("reads, writes, column, out", [
    ({}, {"limit": "cap"}, "limit", "cap"),
    ({"limit": "base"}, {}, "base", "limit"),
    ({"limit": "base"}, {"limit": "cap"}, "base", "cap"),
])
def test_a_relabelled_modifies_name_reaches_the_rows_an_arm_leaves_alone(reads, writes, column, out):
    adjust = branch(risky, halve_limit, modifies=["limit"], name="adjust")
    frame = pl.DataFrame({"score": [400.0, 700.0], column: [1000.0, 1000.0]})
    assert assert_equivalent(adjust.relabel(reads=reads, writes=writes), frame)[out].to_list() == [500.0, 1000.0]
