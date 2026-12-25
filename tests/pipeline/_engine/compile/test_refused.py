"""A construct a kernel would answer wrongly runs in Python, with a warning that says what to write instead."""
import warnings
from typing import TypedDict

import numpy as np
import polars as pl
import pytest
from numba import njit
from numba.extending import intrinsic

from decikit.exceptions import FallbackWarning, StrictCompileError
from decikit.pipeline import FusedEngine, ParamTable, flow, param, param_table
from decikit.pipeline.steps import branch, helper
from decikit.types import Columnar, Currency, Decimal, Text

ENGINES = ("interpreted", "stepped", "fused", "polars")
LOOKUP = r"write the members as floats, `x in \{12\.0, 24\.0\}`"
STORE = r"start it with the type it will hold, `\[0\.0\] \* n` for floats"
TEXT = r"compare the value itself, and give it to an error beside the text"
RANGE = r"write `0 <= x < n`"
NAME = "term"


class Txn(TypedDict):
    amount: float
    bucket: int
    flagged: bool


# Lookups: 12.9 would be cut to 12.

def member(x: float) -> bool:
    return x in {12, 24}


def not_member(x: float) -> bool:
    return x not in {12, 24}


def null_or_member(gap: float | None) -> bool:
    return gap in {12, 24}


def member_of_a_built_set(x: float) -> bool:
    return x in set([12, 24])


def param_in_a_set(k: int, cap: float = param(12.9)) -> bool:
    return cap in {k, 12, 24}


def pair_in_a_set(x: float) -> bool:
    return (x, 1) in {(12, 1), (24, 1)}


def number_in_a_bool_set(k: int) -> bool:
    return k in {True}


def key_of_a_dict(x: float) -> bool:
    return x in {12: 1}


def pair_in_a_dict(x: float) -> bool:
    return (x, 1) in {(12, 1): 1}


def item_of_a_dict(whole: float) -> float:
    return {12: 0.5}[whole]


def deleted_from_a_dict(x: float) -> int:
    d = {(12, 1): 1, (24, 1): 1}
    try:
        del d[(x, 1)]
    except Exception:
        return 0
    return len(d)


def in_an_inner_function(x: float) -> bool:
    def known(v):
        return v in {12, 24}

    return known(x)


def in_a_comprehension(x: float) -> int:
    return sum([1 for v in [x, 24.5] if v in {12, 24}])


@helper(signatures=[((float,), bool)])
def known_term(x):
    return x in {12, 24}


def in_a_helper(x: float) -> bool:
    return known_term(x)


# Stores: 2.75 would be cut to 2.

def total_of_a_bucket(txns: Columnar[Txn]) -> float:
    totals = [0] * 3
    for j in range(len(txns.amount)):
        totals[txns.bucket[j]] += txns.amount[j]
    return totals[0]


def stored_in_a_list(x: float) -> float:
    xs = [0, 0]
    xs[1] = x
    return xs[1]


def stored_in_an_inner_list(x: float) -> float:
    xs = [[0, 0], [0, 0]]
    xs[0][1] = x
    return xs[0][1]


def joined_to_a_list(x: float) -> float:
    xs = [0]
    xs += [x]
    return xs[1]


def pair_stored_in_a_list(x: float) -> float:
    pairs = [(0, 0.0)] * 2
    pairs[1] = (x, 1.0)
    return pairs[1][0]


def counted_in_a_bool_list(k: int) -> int:
    seen = [False] * 2
    seen[1] += k
    return seen[1]


def stored_in_a_dict(x: float) -> float:
    d = {1: 0}
    d[1] += x
    return d[1]


def pair_stored_in_a_dict(x: float) -> float:
    d = {1: (0, 0)}
    d[1] = (x, 1)
    return d[1][0]


# Text: a kernel writes `<object type:float64>`.

def digits(x: float) -> int:
    return len(str(x))


def digits_by_keyword(x: float) -> int:
    return len(str(object=x))


def in_an_f_string(x: float) -> bool:
    return f"x={x}" == "x=12.9"


def by_repr(x: float) -> bool:
    return repr(x) == "12.9"


def repr_of_text(k: int) -> bool:
    return repr("it's") == '"it\'s"'


def by_another_name(x: float) -> bool:
    text = str
    return text(x) == "12.9"


def text_in_a_comprehension(x: float) -> bool:
    return ",".join([str(v) for v in [x, 1.0]]) == "12.9,1.0"


def text_of_a_tuple(k: int) -> bool:
    return str((k, 1)) == "(3, 1)"


def text_of_none(k: int) -> bool:
    return str(None) == "None"


def text_of_a_null(gap: float | None) -> bool:
    return str(gap) == "None"


def text_of_a_currency(amount: Currency) -> bool:
    return str(amount) == "2.0000"


def text_of_a_decimal(rate: Decimal[18, 2]) -> bool:
    return f"{rate}" == "2.50"


def text_of_a_text(employer: Text) -> bool:
    return f"{employer}" == "Text('GOV')"


def text_of_a_field(txns: Columnar[Txn]) -> int:
    return len(str(txns.amount[0]))


# The others.

def money_in_a_range(amount: Currency) -> bool:
    return amount in range(3)


def money_not_in_a_range(amount: Currency) -> bool:
    return amount not in range(3)


def inverted(flag: bool) -> int:
    return ~flag


RECORD = {"x": 12.9, "whole": 12.0, "k": 3, "gap": None, "flag": True, "amount": "2", "rate": "2.5", "employer": "GOV",
          "txns": [{"amount": 0.75, "bucket": 0, "flagged": True}, {"amount": 0.75, "bucket": 0, "flagged": False}]}
REFUSED = [(step, want, says) for says, cases in {
    LOOKUP: [(member, False), (not_member, True), (null_or_member, False), (member_of_a_built_set, False),
             (param_in_a_set, False), (pair_in_a_set, False), (number_in_a_bool_set, False), (key_of_a_dict, False),
             (pair_in_a_dict, False), (item_of_a_dict, 0.5), (deleted_from_a_dict, 0), (in_an_inner_function, False),
             (in_a_comprehension, 0), (in_a_helper, False)],
    STORE: [(total_of_a_bucket, 1.5), (stored_in_a_list, 12.9), (stored_in_an_inner_list, 12.9), (joined_to_a_list, 12.9),
            (pair_stored_in_a_list, 12.9), (counted_in_a_bool_list, 3), (stored_in_a_dict, 12.9),
            (pair_stored_in_a_dict, 12.9)],
    TEXT: [(digits, 4), (digits_by_keyword, 4), (in_an_f_string, True), (by_repr, True), (repr_of_text, True),
           (by_another_name, True), (text_in_a_comprehension, True), (text_of_a_tuple, True), (text_of_none, True),
           (text_of_a_null, True), (text_of_a_currency, True), (text_of_a_decimal, True), (text_of_a_text, True),
           (text_of_a_field, 4)],
    RANGE: [(money_in_a_range, True), (money_not_in_a_range, False)],
    "write `not x`": [(inverted, -2)],
}.items() for step, want in cases]
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def answers(steps, engine, record):
    exe = flow(*steps, name="p").compile(engine)
    names = [s.__name__ for s in steps]
    frame = pl.DataFrame([record] * 2, schema_overrides={"gap": pl.Float64}).with_columns(
        *(pl.col(c).cast(pl.Decimal(18, s)) for c, s in (("amount", 4), ("rate", 2)) if c in record))
    out = exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)
    one = exe.run(record)
    return [{n: one[n] for n in names}, *out.select(names).to_dicts()]


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_every_refused_construct_gives_pythons_answer(engine):
    want = {step.__name__: want for step, want, _ in REFUSED}
    assert answers([step for step, *_ in REFUSED], engine, RECORD) == [want] * 3


def test_fused_warns_for_each_refused_step():
    exe = flow(*(step for step, *_ in REFUSED), name="p").compile("fused")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exe.run(RECORD)
    said = sorted(str(w.message) for w in caught if w.category is FallbackWarning)
    assert [m.split(" ")[0] for m in said] == sorted(f"p/{step.__name__}" for step, *_ in REFUSED)
    assert all(" runs in Python, row by row: " in m and "NotCompiled: " in m for m in said)


@pytest.mark.parametrize("step, says", [(step, says) for step, _, says in REFUSED], ids=lambda v: getattr(v, "__name__", ""))
def test_strict_compile_refuses_and_says_what_to_write(step, says):
    with pytest.raises(StrictCompileError, match=says):
        FusedEngine(strict_compile=True).bind(flow(step, name="p")).run(RECORD)


# What the messages say to write, and what the table must leave alone.

def floats_in_a_set(x: float) -> bool:
    return x in {12.0, 24.0}


def null_among_floats(gap: float | None) -> bool:
    return gap in {12.0, 24.0}


def float_in_a_tuple(x: float) -> bool:
    return x in (12, 24)


def pair_of_floats_in_a_dict(x: float) -> float:
    return {(12.0, 1): 0.1}.get((x, 1), 0.0)


def int_in_a_set(k: int) -> bool:
    return k in {3, 4}


def int_among_floats(k: int) -> bool:
    return k in {3.0, 4.5}


def bool_among_ints(flag: bool) -> bool:
    return flag in {1, 2}


def list_of_floats(x: float) -> float:
    xs = [0.0] * 3
    xs[1] = 2
    xs[2] += x
    xs += [x]
    return sum(xs)


def list_of_ints(k: int, flag: bool) -> int:
    xs = [0] * 3
    xs[0] = flag
    xs[1] += k
    return sum(xs)


def list_that_becomes_floats(x: float) -> float:
    xs = [1]
    xs.append(x)
    return xs[1]


def set_that_becomes_floats(x: float) -> bool:
    s = {1}
    s.add(x)
    return x in s


def cut_by_an_int_array(x: float) -> float:
    xs = np.zeros(2, np.int64)
    xs[1] = x
    return xs[1]


def text_of_an_int(k: int) -> bool:
    return str(k) + f"{-k}" + repr(k) == "3-33"


def text_of_a_bool(flag: bool) -> bool:
    return str(flag) == "True"


def text_of_text(k: int) -> bool:
    return f"{NAME}{str()}{str('s')} {k}" == "terms 3"


def value_beside_the_text(x: float, amount: Currency) -> float:
    if x < 0 or amount < 0:
        raise ValueError("too low", x, amount)
    return x


def int_in_the_text(k: int) -> int:
    if k < 0:
        raise ValueError(f"{NAME} {k} is too low")
    return k


def money_between(amount: Currency) -> bool:
    return 0 <= amount < 3


def number_in_a_range(x: float, k: int) -> bool:
    return x not in range(20) and k in range(4)


def inverted_int(k: int) -> int:
    return ~k


def negated(flag: bool) -> bool:
    return not flag


def inverted_mask(txns: Columnar[Txn]) -> float:
    return float(txns.amount[~txns.flagged].sum())


def inverted_comparison(txns: Columnar[Txn]) -> float:
    return float(np.where(~(txns.amount > 1.0), txns.amount, 0.0).sum())


def inverted_isnan(txns: Columnar[Txn]) -> bool:
    return bool(np.any(~np.isnan(txns.amount) & ~txns.flagged))


@intrinsic
def _same(typingctx, x):
    return x(x), lambda context, builder, sig, args: args[0]


KEPT = [(floats_in_a_set, False), (null_among_floats, False), (float_in_a_tuple, False), (pair_of_floats_in_a_dict, 0.0),
        (int_in_a_set, True), (int_among_floats, True), (bool_among_ints, True), (list_of_floats, 27.8),
        (list_of_ints, 4), (list_that_becomes_floats, 12.9), (set_that_becomes_floats, True), (cut_by_an_int_array, 12.0),
        (text_of_an_int, True), (text_of_a_bool, True), (text_of_text, True), (value_beside_the_text, 12.9),
        (int_in_the_text, 3), (money_between, True), (number_in_a_range, True), (inverted_int, -4), (negated, False),
        (inverted_mask, 0.75), (inverted_comparison, 1.5), (inverted_isnan, True)]


@pytest.mark.filterwarnings("error::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
def test_the_suggested_rewrites_and_right_answers_stay_compiled(engine):
    want = {step.__name__: want for step, want in KEPT}
    assert answers([step for step, _ in KEPT], engine, RECORD) == [want] * 3


def test_a_step_that_calls_a_numba_intrinsic_still_compiles():
    def through_an_intrinsic(x: float) -> float:
        return _same(x)

    exe = flow(through_an_intrinsic, name="p").compile("fused")
    assert exe.run({"x": 12.9})["through_an_intrinsic"] == 12.9 and exe.fallbacks() == {}


# A step with a param_table is compiled at its first launch, not when the pipeline is built.

def tabled(x: float, caps: ParamTable = param_table({"cap": float}, default=[{"cap": 1.0}, {"cap": 2.0}])) -> float:
    totals = [0] * 2
    for j in range(len(caps.cap)):
        totals[j] += x * caps.cap[j]
    return totals[0] + totals[1]


def fee(x: float) -> float:
    return x * 0.01


TABLED = {"step": flow(tabled, name="p"),
          "arm": flow(branch("flag", tabled, fee, modifies=["tabled"], name="b"), name="p")}


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where", TABLED)
def test_a_step_refused_at_its_first_launch_gives_pythons_answer(where, engine):
    exe = TABLED[where].compile(engine)
    frame = pl.DataFrame({"x": [0.75, 1.5], "flag": [True, True]})
    out = exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)
    assert out["tabled"].to_list() == [2.25, 4.5]
    assert exe.run({"x": 0.75, "flag": True})["tabled"] == 2.25


@pytest.mark.parametrize("where", TABLED)
def test_a_step_refused_at_its_first_launch_is_reported(where):
    record = {"x": 0.75, "flag": True}
    with pytest.warns(FallbackWarning, match=STORE):
        TABLED[where].compile("fused").run(record)
    with pytest.raises(StrictCompileError, match=STORE):
        FusedEngine(strict_compile=True).bind(TABLED[where]).run(record)


@njit
def theirs(x):
    totals = [0]
    totals[0] = x
    return totals[0], x in {12, 24}, ~(x > 1), len(f"{x}")


def through_njit(x: float) -> float:
    total, found, high, size = theirs(x)
    return total + found + high + size


@pytest.mark.parametrize("engine", ENGINES)
def test_a_users_own_njit_function_keeps_numbas_answers(engine):
    assert theirs(12.9) == (12, True, False, 21)
    exe = flow(through_njit, name="p").compile(engine)
    assert exe.run({"x": 12.9})["through_njit"] == 34.0 and exe.fallbacks() == {}
