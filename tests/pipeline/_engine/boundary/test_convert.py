"""The conversion rules: what each declared type takes, as a Python value and as a polars column, and how it refuses."""
import datetime as dt
import math
from decimal import Decimal as D
from typing import Annotated, Literal, NotRequired, TypedDict

import numpy as np
import polars as pl
import pytest

from decikit.exceptions import DecikitError, NotIntegralError
from decikit.pipeline._engine.boundary.convert import array_of, in_rows, rule_for, series_of, store, store_series
from decikit.pipeline._engine.boundary.errors import ArrowKindError, OutOfRangeError
from decikit.pipeline._engine.ir.decls import FeatureKind as K
from decikit.pipeline._engine.ir.decls import feature_kind
from decikit.types import Currency, Decimal, Text

DAY, MIDNIGHT, NINE = dt.date(2024, 1, 1), dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 1, 9)
Refused, NotWhole, TooBig = ArrowKindError, NotIntegralError, OutOfRangeError


@pytest.mark.parametrize("annotation,kind", [
    (float, K.F64), (int, K.I64), (bool, K.BOOL), (str, K.CODE), (bytes, K.STR),
    (float | None, K.F64), (int | None, K.F64), (None, K.F64), (object, K.F64),
])
def test_an_annotation_lands_in_its_feature_kind_and_optional_int_is_f64(annotation, kind):
    assert feature_kind(annotation) is kind


TAKEN = [
    (float, 3, 3.0), (float, True, 1.0), (float, D("1.5"), 1.5), (float, 2**53 + 1, 2.0**53),
    (int, 7.0, 7), (int, True, 1), (int, D("7"), 7), (int, 2**63 - 1, 2**63 - 1), (int, -2.0**63, -2**63),
    (bool, 2, True), (bool, 0.0, False), (bool, 0.5, True), (bool, D("0"), False), (bool, D("1.5"), True),
    (Currency, 3, 30000), (Currency, 1.5, 15000), (Currency, 1.00005, 10001), (Currency, "1.5", 15000),
    (Currency, D("1.50005"), 15000), (Currency, D("1.50015"), 15002), (Decimal[10, 2], D("-19.995"), -2000),
    (str, "a", "a"), (Text, "a", "a"), (Text, b"a", b"a"), (Literal["a", "b"], "c", "c"),
    (dt.date, DAY, DAY), (dt.date, MIDNIGHT, DAY), (dt.datetime, DAY, MIDNIGHT), (dt.datetime, NINE, NINE),
    (dt.time, dt.time(9), dt.time(9)), (dt.timedelta, dt.timedelta(1), dt.timedelta(1)),
    (list[int], [1], [1]), (object, "x", "x"),
]
REFUSED = [
    (float, "1.5", Refused), (float, DAY, Refused), (float, [1.0], Refused),
    (int, 7.5, NotWhole), (int, math.nan, NotWhole), (int, math.inf, NotWhole), (int, D("7.5"), NotWhole),
    (int, 2**63, TooBig), (int, 1e19, TooBig), (int, D(2**63), TooBig), (int, "7", Refused), (int, DAY, Refused),
    (bool, "False", Refused), (bool, MIDNIGHT, Refused),
    (Currency, True, Refused), (Currency, math.nan, Refused), (Currency, 1e15, TooBig), (Currency, "1e15", TooBig),
    (Currency, D(10**15), TooBig), (Currency, 10**15, TooBig), (Currency, "abc", Refused), (Currency, DAY, Refused),
    (str, 71, Refused), (str, True, Refused), (str, b"a", Refused), (str, DAY, Refused), (Text, 71, Refused),
    (Literal["a", "b"], 1, Refused),
    (dt.date, NINE, Refused), (dt.date, "2024-01-01", Refused), (dt.date, 5, Refused), (dt.datetime, 5, Refused),
    (dt.time, MIDNIGHT, Refused), (dt.timedelta, 5, Refused),
]


def both_ways(annotation, value):
    """What a record's value and a column's are stored as: each `(value of row 1, error)`, and the two must agree."""
    rule, got = rule_for(annotation), []
    for way in (lambda: store([None, value], rule, in_rows("input 'x'", 2)),
                lambda: store_series(pl.Series("x", [None, value]), rule, in_rows("input 'x'", 2))):
        try:
            values, valid = way()
            assert values.dtype == rule.dtype and valid.tolist() == [False, True]
            got.append((values.tolist()[1], None))
        except DecikitError as e:
            got.append((None, e))
    return got


@pytest.mark.parametrize("annotation, value, want", TAKEN, ids=str)
def test_a_value_its_type_takes_is_stored_the_same_from_a_record_and_a_column(annotation, value, want):
    for optional in (annotation, None if annotation is None else annotation | None):
        for got, error in both_ways(optional, value):
            assert error is None and got == want and type(got) is type(want)


@pytest.mark.parametrize("annotation, value, error", REFUSED, ids=str)
def test_a_value_its_type_does_not_take_is_refused_in_the_same_words(annotation, value, error):
    record, column = (e for _, e in both_ways(annotation, value))
    assert type(record) is type(column) is error
    assert str(record).startswith("input 'x' (row 1) is declared ")
    # Polars holds a big number as a Decimal; the value is said as the column has it.
    assert str(record) == str(column) or isinstance(value, (int, D))


@pytest.mark.parametrize("annotation, value, said", [
    (dt.date, "2024-01-01", "input 'x' is declared date but got str '2024-01-01'; convert it, or declare the type the data has"),
    (int | None, 7.5, "input 'x' is declared int but got float 7.5: a float must be a whole number (7.0), and is never "
                      "truncated; round it in a step, or declare the value float"),
    (int, 2**63, "input 'x' is declared int but got int 9223372036854775808, which does not fit an int64"),
    (float, 10**400, "input 'x' is declared float but got int 1" + "0" * 95 + ", which does not fit a float64"),
    (Currency | None, 1e15, "input 'x' is declared Currency but got float 1000000000000000.0, which does not fit an int64"),
    (Decimal[10, 2], True, "input 'x' is declared Decimal[10, 2] but got bool True; convert it, or declare the type the data has"),
    (dt.date, NINE, "input 'x' is declared date but got datetime.datetime(2024, 1, 1, 9, 0); convert it, or declare the type the "
                    "data has"),
    (Text, 71, "input 'x' is declared str but got int 71; convert it, or declare the type the data has"),
])
def test_a_refusal_says_what_was_declared_and_what_came(annotation, value, said):
    with pytest.raises(DecikitError) as e:
        store([value], rule_for(annotation), in_rows("input 'x'", 1))
    assert str(e.value) == said


def test_a_range_error_is_caught_as_an_arrow_kind_error_or_an_overflow():
    assert issubclass(OutOfRangeError, ArrowKindError) and issubclass(OutOfRangeError, OverflowError)


NUMBERS = [pl.Int8, pl.Int64, pl.UInt8, pl.UInt64, pl.Int128, pl.Float32, pl.Float64, pl.Decimal(38, 0)]


@pytest.mark.parametrize("dtype", NUMBERS, ids=str)
@pytest.mark.parametrize("annotation, want", [(float, [3.0, None, 0.0]), (int, [3, None, 0]), (bool, [True, None, False]),
                                              (Currency, [30000, None, 0])], ids=str)
def test_every_numeric_column_is_read_as_the_number_it_holds(annotation, want, dtype):
    s = series_of(pl.Series("x", [3, None, 0]).cast(dtype), rule_for(annotation), in_rows("x", 3))
    assert s.to_list() == want and s.dtype == {float: pl.Float64, bool: pl.Boolean}.get(annotation, pl.Int64)


@pytest.mark.parametrize("annotation, value, dtype", [
    (int, 2**63, pl.UInt64), (int, 2**63, pl.Int128), (int, 1e19, pl.Float32), (int, D(2**63), pl.Decimal(38, 0)),
    (Currency, 2**62, pl.Int64), (Currency, 2**64 - 1, pl.UInt64), (Currency, D("9" * 30), pl.Decimal(38, 0)),
    (Currency, D("1e15"), pl.Decimal(38, 4)), (Decimal[19, 18], 2**100, pl.Int128),
], ids=str)
def test_a_column_value_beyond_int64_is_refused_by_row_never_wrapped(annotation, value, dtype):
    s = pl.Series("x", [1, None, value], dtype=dtype, strict=False)
    with pytest.raises(OutOfRangeError, match=r"^x \(row 2\) is declared .* which does not fit an int64$"):
        series_of(s, rule_for(annotation), in_rows("x", 3))


@pytest.mark.parametrize("annotation", [float, int, bool, Currency, str, Text, dt.date], ids=str)
@pytest.mark.parametrize("dtype", [pl.Null, pl.String, pl.Int64, pl.Date], ids=str)
@pytest.mark.parametrize("n", [0, 2])
def test_a_column_with_no_value_in_it_is_all_null_whatever_its_dtype(annotation, dtype, n):
    values, valid = store_series(pl.Series("x", [None] * n, dtype=dtype), rule_for(annotation), in_rows("x", n))
    assert values.dtype == rule_for(annotation).dtype and len(values) == n
    assert not n or not valid.any()


def test_text_is_read_from_every_text_column():
    for dtype in (pl.String, pl.Categorical, pl.Enum(["a", "b"])):
        assert store_series(pl.Series("x", ["a", None], dtype=dtype), rule_for(str), in_rows("x", 2))[0].tolist() == ["a", None]


def test_an_object_column_is_judged_by_its_values():
    s = pl.Series("x", [1, 2.0, None], dtype=pl.Object)
    assert series_of(s, rule_for(int), in_rows("x", 3)).to_list() == [1, 2, None]
    with pytest.raises(ArrowKindError, match=r"x \(row 1\) is declared str but got float 2.0"):
        series_of(pl.Series("x", ["a", 2.0], dtype=pl.Object), rule_for(str), in_rows("x", 2))


class Item(TypedDict):
    price: float
    promo: NotRequired[str]


def test_an_absent_key_is_left_out_of_a_columns_values_too():
    s = pl.Series("x", [{"price": 1.0, "promo": None}, {"price": 2.0, "promo": "a"}])
    assert store_series(s, rule_for(Item), in_rows("x", 2))[0].tolist() == [{"price": 1.0}, {"price": 2.0, "promo": "a"}]


def test_a_rule_does_not_depend_on_the_metadata_beside_a_type():
    assert rule_for(Annotated[int, {"unhashable": 1}]) == rule_for(int)
    assert rule_for(Annotated[Decimal[10, 2] | None, ["unhashable"]]).scale == 2


@pytest.mark.parametrize("values, dtype, want", [
    ([1, 2], np.int64, [1, 2]), ([2**53 + 1, 1.0], np.int64, [2**53 + 1, 1]), ([True, 2], np.int64, [1, 2]),
    ([np.int8(3), np.float32(4)], np.int64, [3, 4]), ([], np.int64, []), ([[1], (2, 3)], object, [[1], (2, 3)]),
], ids=str)
def test_mixed_numbers_reach_an_array_exactly(values, dtype, want):
    values, valid = array_of(values, np.dtype(dtype), in_rows("x", 2))
    assert values.dtype == dtype and values.tolist() == want and valid is None
