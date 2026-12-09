from datetime import date, datetime
from decimal import Decimal

import polars as pl
import pytest

import decikit.pipeline._engine.boundary.dtypes as dtypes_mod
from decikit.pipeline._engine.boundary._arrow.plan import ArrowKindError
from decikit.pipeline._engine.boundary.dtypes import (
    NeedsKernelSplit, cast_frame, cast_series, plan_column,
)
from decikit.pipeline._engine.ir.decls import FeatureKind as K
from decikit.pipeline._engine.ir.decls import feature_kind


@pytest.mark.parametrize("annotation,kind", [
    (float, K.F64), (int, K.I64), (bool, K.BOOL), (str, K.CODE), (bytes, K.STR),
    (float | None, K.F64), (int | None, K.F64), (None, K.F64), (object, K.F64),
])
def test_an_annotation_lands_in_its_feature_kind_and_optional_int_is_f64(annotation, kind):
    assert feature_kind(annotation) is kind


@pytest.mark.parametrize("dtype,kind", [
    (pl.Float64(), K.F64), (pl.Float32(), K.F64),
    (pl.Int8(), K.I64), (pl.Int16(), K.I64), (pl.Int32(), K.I64), (pl.Int64(), K.I64),
    (pl.UInt8(), K.I64), (pl.UInt16(), K.I64), (pl.UInt32(), K.I64),
    (pl.Date(), K.I64), (pl.Datetime("us"), K.I64), (pl.Duration("ms"), K.I64), (pl.Time(), K.I64),
    (pl.Boolean(), K.BOOL), (pl.String(), K.STR),
])
def test_a_dtype_nanoarrow_reads_natively_gets_no_cast(dtype, kind):
    plan = plan_column("x", dtype, kind)
    assert plan.cast is None


@pytest.mark.parametrize("dtype,kind,cast", [
    (pl.Int64(), K.F64, pl.Float64()),
    (pl.Boolean(), K.F64, pl.Float64()),
    (pl.Date(), K.F64, pl.Float64()),
    (pl.Float64(), K.I64, pl.Int64()),
    (pl.UInt64(), K.I64, pl.Int64()),
    (pl.Boolean(), K.I64, pl.Int64()),
    (pl.Int64(), K.BOOL, pl.Boolean()),
    (pl.Decimal(18, 2), K.I64, pl.Int64()),
    (pl.Decimal(18, 2), K.F64, pl.Float64()),
    (pl.Categorical(), K.STR, pl.String()),
    (pl.Null(), K.F64, pl.Float64()),
])
def test_a_castable_mismatch_gets_exactly_one_frame_tier_cast(dtype, kind, cast):
    plan = plan_column("x", dtype, kind)
    assert plan.cast == cast


@pytest.mark.parametrize("dtype", [
    pl.List(pl.Float64()), pl.Array(pl.Int64(), 2), pl.Struct({"a": pl.Float64()}), pl.Object(), pl.Binary(),
])
def test_a_column_with_no_flat_form_needs_a_kernel_split_by_name(dtype):
    with pytest.raises(NeedsKernelSplit) as exc_info:
        plan_column("amounts", dtype, K.F64)
    exc = exc_info.value
    assert exc.column == "amounts" and exc.dtype == dtype
    assert "'amounts'" in str(exc) and str(dtype) in str(exc) and "kernel-split" in str(exc)


def test_needs_kernel_split_is_an_arrow_kind_error():
    assert issubclass(NeedsKernelSplit, ArrowKindError) and issubclass(NeedsKernelSplit, TypeError)


@pytest.mark.parametrize("dtype,kind", [
    (pl.String(), K.F64), (pl.String(), K.I64), (pl.Categorical(), K.I64),
    (pl.Int64(), K.STR),
])
def test_a_pair_with_no_cast_is_left_for_the_import_to_refuse(dtype, kind):
    plan = plan_column("x", dtype, kind)
    assert plan.cast is None


@pytest.mark.parametrize("dtype", [pl.String(), pl.Categorical(), pl.Float64()])
def test_a_str_input_is_refused_by_name_whatever_its_column(dtype):
    with pytest.raises(ArrowKindError, match=r"column 'x' is declared str"):
        plan_column("x", dtype, K.CODE)


def mantissa(series, scale):
    return cast_series(series, plan_column(series.name, series.dtype, K.I64, scale))


def test_a_decimal_reads_as_its_int64_mantissa_at_the_declared_scale():
    s = pl.Series("amount", [Decimal("19.99"), Decimal("5.00"), None], dtype=pl.Decimal(18, 2))
    out = mantissa(s, 2)
    assert out.dtype == pl.Int64 and out.to_list() == [1999, 500, None]
    assert mantissa(s, 4).to_list() == [199900, 50000, None]


def test_a_decimal_of_another_scale_is_rescaled_half_even():
    s = pl.Series("amount", [Decimal("19.9950"), Decimal("19.9850"), Decimal("-19.9950"), Decimal("19.9951")], dtype=pl.Decimal(18, 4))
    assert mantissa(s, 2).to_list() == [2000, 1998, -2000, 2000]
    s = pl.Series("amount", [Decimal("7")], dtype=pl.Decimal(18, 0))
    assert mantissa(s, 2).to_list() == [700]


def test_an_integer_column_declared_a_decimal_is_whole_units():
    s = pl.Series("amount", [3, -4, None], dtype=pl.Int32)
    plan = plan_column("amount", s.dtype, K.I64, 2)
    assert plan.cast == pl.Int64() and plan.scale == 2
    assert cast_series(s, plan).to_list() == [300, -400, None]


def test_a_float_column_declared_a_decimal_is_left_for_the_import_to_refuse():
    plan = plan_column("amount", pl.Float64(), K.I64, 2)
    assert plan.cast is None


def test_a_decimal_column_declared_float_casts_to_the_value_in_the_frame_tier():
    s = pl.Series("amount", [Decimal("1.25")], dtype=pl.Decimal(10, 2))
    out = cast_series(s, plan_column("amount", s.dtype, K.F64))
    assert out.dtype == pl.Float64 and out.to_list() == [1.25]


def test_a_decimal_that_does_not_fit_int64_at_the_scale_needs_a_kernel_split_not_a_crash():
    s = pl.Series("m", [Decimal("9" * 30)], dtype=pl.Decimal(38, 0))
    with pytest.raises(NeedsKernelSplit, match=r"column 'm'.*does not fit a Decimal at scale 0"):
        mantissa(s, 0)
    s = pl.Series("m", [Decimal("922337203685478")], dtype=pl.Decimal(38, 0))
    with pytest.raises(NeedsKernelSplit, match=r"column 'm'.*does not fit a Decimal at scale 4"):
        mantissa(s, 4)


def test_a_rust_panic_during_a_cast_is_caught_even_though_it_is_not_an_exception(monkeypatch):
    class FakePanic(BaseException):
        pass

    def _boom(series, scale):
        raise FakePanic("pretend Rust panic")

    monkeypatch.setattr(dtypes_mod, "decimal_mantissa", _boom)
    s = pl.Series("m", [Decimal("1.23")], dtype=pl.Decimal(18, 2))
    with pytest.raises(NeedsKernelSplit, match="FakePanic"):
        mantissa(s, 2)


def test_temporal_columns_declared_float_cast_through_their_storage_integer():
    s = pl.Series("t", [datetime(1970, 1, 1, 0, 0, 1), None], dtype=pl.Datetime("us"))
    assert cast_series(s, plan_column("t", s.dtype, K.F64)).to_list() == [1_000_000.0, None]
    d = pl.Series("d", [date(1970, 1, 3)])
    assert cast_series(d, plan_column("d", d.dtype, K.F64)).to_list() == [2.0]


def test_cast_frame_returns_a_new_frame_and_never_retypes_the_callers_columns():
    frame = pl.DataFrame({"a": [1.0, 2.0], "s": pl.Series(["x", "y"], dtype=pl.Categorical), "k": [3, 4]})
    casts = [(0, plan_column("a", pl.Float64(), K.I64)), (1, plan_column("s", pl.Categorical(), K.STR))]
    out = cast_frame(frame, casts)
    assert out.dtypes == [pl.Int64, pl.String, pl.Int64] and out.columns == frame.columns
    assert frame.dtypes == [pl.Float64, pl.Categorical, pl.Int64]
    assert out["a"].to_list() == [1, 2] and out["k"].to_list() == [3, 4]


def test_a_uint64_that_fits_int64_reads_and_one_that_does_not_is_refused_not_wrapped():
    plan = plan_column("x", pl.UInt64(), K.I64)
    assert cast_series(pl.Series("x", [1, 2**63 - 1], dtype=pl.UInt64), plan).to_list() == [1, 2**63 - 1]
    with pytest.raises(NeedsKernelSplit):
        cast_series(pl.Series("x", [2**63 + 5], dtype=pl.UInt64), plan)
