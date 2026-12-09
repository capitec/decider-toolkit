"""The compiled nanoarrow shim and FrameView: strings, slices, chunks, nulls, dictionaries, the cache."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import textwrap
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numba import njit

pytest.importorskip("decikit.pipeline._engine.boundary._arrow._shim", exc_type=ImportError, reason="the Arrow shim can't be built here (no C compiler)")

import decikit.pipeline._engine.boundary._arrow as arrow  # noqa: E402
from decikit.pipeline._engine.boundary._arrow import _build  # noqa: E402
from decikit.pipeline._engine.boundary._arrow._shim import GET_STRING_ADDR, lib  # noqa: E402
from decikit.types.numba_intrinsics import load_f64, load_i64, load_u8  # noqa: E402
from decikit.pipeline._engine.boundary._arrow.kernels import string_spans  # noqa: E402
from decikit.pipeline._engine.boundary._arrow.plan import FramePlan  # noqa: E402
from decikit.pipeline._engine.boundary.errors import ArrowKindError  # noqa: E402
from decikit.pipeline._engine.boundary._arrow.view import FrameView  # noqa: E402
from decikit.pipeline._engine.ir.decls import FeatureKind as K  # noqa: E402

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# The exact cases that misread silently: inline (<= 12 bytes) vs out-of-line
# (>= 13 bytes) Utf8View elements, empty, null, multi-byte, long.
STRINGS = [
    "",                    # empty: length 0, inline
    "a",
    "twelve chars",        # 12 bytes: the LAST inline length
    "thirteen char",       # 13 bytes: the FIRST out-of-line length
    "x" * 12,
    "y" * 13,
    None,                  # null: validity bit clear
    "héllo wörld",         # 13 bytes of UTF-8 for 11 code points: out of line
    "日本語のテキスト",         # 3 bytes per code point
    "emoji 🚀🚀",           # 4-byte sequences
    "a" * 100,
    "z",
]
assert len("twelve chars".encode()) == 12 and len("thirteen char".encode()) == 13
assert len("héllo wörld".encode()) == 13


def _encoded(values):
    return [None if v is None else v.encode("utf-8") for v in values]


def _view(df, kinds: dict) -> FrameView:
    return FrameView(FramePlan(kinds.items(), df.columns)).bind(df)


_STORAGE = {3: "uint8", 7: "uint32", 8: "int32", 10: "int64", 41: "string_view"}   # nanoarrow's ArrowType


def _describe(fv: FrameView) -> list[dict]:
    out = []
    for name in fv.plan.names:
        v = fv.child_view(name)
        d = lib.sm_view_dictionary(v)
        out.append({
            "name": name, "arrow_type": fv.arrow_type(name), "offset": lib.sm_view_offset(v),
            "storage_type": _STORAGE.get(lib.sm_view_storage_type(v)),
            "n_variadic_buffers": lib.sm_view_n_variadic_buffers(v),
            "dictionary_length": lib.sm_view_length(d) if d else None,
            "dictionary_storage_type": _STORAGE.get(lib.sm_view_storage_type(d)) if d else None,
        })
    return out


def _nullable(values, valid):
    """Python-level view of a column: None where the validity bit was clear (`valid=None`: no nulls)."""
    values = values.tolist() if isinstance(values, np.ndarray) else values
    return values if valid is None else [v if ok else None for v, ok in zip(values, valid)]


def _strings(spans):
    """The bytes of a STR column's `(address, length)` spans (copies), `None` for a null."""
    return [None if ln < 0 else ctypes.string_at(int(a), int(ln)) for a, ln in spans.tolist()]


# ---------------------------------------------------------------------------
# strings round-trip against Python's own str.encode("utf-8")
# ---------------------------------------------------------------------------

def test_strings_round_trip_including_the_inline_boundary_empty_null_and_multibyte():
    df = pl.DataFrame({"s": STRINGS})
    with _view(df, {"s": K.STR}) as fv:
        assert _describe(fv)[0]["arrow_type"] == "string_view"       # polars 1.41 exports Utf8View
        (spans,), (valid,) = fv.columns()
        assert _strings(spans) == _encoded(STRINGS)
        assert spans[:, 1].tolist() == [-1 if s is None else len(s.encode("utf-8")) for s in STRINGS]
        assert valid.tolist() == [s is not None for s in STRINGS]


def test_get_string_through_the_accessor_pointer_matches_lengths_and_nulls():
    df = pl.DataFrame({"s": STRINGS})
    with _view(df, {"s": K.STR}) as fv:
        pairs = np.empty((fv.n, 2), np.int64)
        string_spans(np.uint64(GET_STRING_ADDR), np.uint64(fv.child_view("s")), 0, fv.n, pairs)
    assert pairs[:, 1].tolist() == [-1 if s is None else len(s.encode()) for s in STRINGS]


def test_get_string_out_of_range_answers_minus_two_instead_of_reading_past_the_column():
    df = pl.DataFrame({"s": STRINGS})
    with _view(df, {"s": K.STR}) as fv:
        pairs = np.empty((2, 2), np.int64)
        string_spans(np.uint64(GET_STRING_ADDR), np.uint64(fv.child_view("s")), fv.n - 1, 2, pairs)
    assert pairs[1, 1] == -2 and pairs[0, 1] != -2


@pytest.mark.parametrize("a,b", [(0, 6), (1, 9), (3, 12), (7, 12)])
def test_a_sliced_frame_carries_its_offset_on_each_child_and_reads_correctly(a, b):
    n = len(STRINGS)
    df = pl.DataFrame({
        "s": STRINGS,
        "f": [None if i % 4 == 1 else i * 1.5 for i in range(n)],
        "i": [None if i % 5 == 2 else i * 1_000_000_007 for i in range(n)],
        "b": [None if i % 3 == 0 else (i % 2 == 0) for i in range(n)],
    })
    sliced = df[a:b]
    with _view(sliced, {"s": K.STR, "f": K.F64, "i": K.I64, "b": K.BOOL}) as fv:
        assert fv.n == b - a
        assert [d["offset"] for d in _describe(fv)] == [a] * 4        # the struct is 0, the children carry it
        (s, f, i, bo), (_, fm, im, bm) = fv.columns()
        assert _strings(s) == _encoded(STRINGS[a:b])
        assert _nullable(f, fm) == df["f"].to_list()[a:b]
        assert _nullable(i, im) == df["i"].to_list()[a:b]
        assert _nullable(bo, bm) == df["b"].to_list()[a:b]


@pytest.mark.parametrize("n", [12, 5000])
def test_columns_hold_the_frames_values_and_outlive_the_frame(n):
    df = pl.DataFrame({
        "f": [None if i % 4 == 1 else i * 1.5 for i in range(n)],
        "g": [i * 0.25 for i in range(n)],
        "i": [i * 1_000_000_007 for i in range(n)],
        "j": pl.Series([i for i in range(n)], dtype=pl.Int32),
        "b": [None if i % 3 == 0 else (i % 2 == 0) for i in range(n)],
        "s": [None if i % 5 == 0 else "x" * (i % 20) for i in range(n)],
    })[3:]
    kinds = {"f": K.F64, "g": K.F64, "i": K.I64, "j": K.I64, "b": K.BOOL, "s": K.STR}
    with _view(df, kinds) as fv:
        values, masks = fv.columns()
        assert _strings(values[5]) == _encoded(df["s"].to_list())
    f, g, i, j, b = (x.copy() for x in values[:5])
    assert [m is None for m in masks] == [False, True, True, True, False, False]
    assert _nullable(f, masks[0]) == df["f"].to_list() and g.tolist() == df["g"].to_list()
    assert i.tolist() == df["i"].to_list() and j.tolist() == df["j"].to_list()
    assert _nullable(b, masks[4]) == df["b"].to_list()
    assert masks[5].tolist() == [v is not None for v in df["s"].to_list()]
    assert not any(x.flags.writeable for x in values)
    del df, fv
    # A large clean int64/float64 column is read in place, so it must keep its Arrow buffer alive.
    assert values[1].tolist() == g.tolist() and values[2].tolist() == i.tolist()


def test_a_multi_chunk_frame_imports_as_one_struct_and_polars_rechunks_the_caller():
    a = pl.DataFrame({"s": ["a", None], "f": [1.0, 2.0]})
    b = pl.DataFrame({"s": ["bb" * 7, "c"], "f": [3.0, None]})
    df = pl.concat([a, b]).with_columns(pl.Series("z", [1, 2, 3, 4]))
    assert df.n_chunks("all") == [2, 2, 1]                            # columns with DIFFERENT chunk layouts
    with _view(df, {"s": K.STR, "f": K.F64, "z": K.I64}) as fv:
        assert fv.n == 4
        (s, f, z), (_, fm, zm) = fv.columns()
        assert _strings(s) == [b"a", None, b"bb" * 7, b"c"]
        assert _nullable(f, fm) == [1.0, 2.0, 3.0, None]
        assert z.tolist() == [1, 2, 3, 4] and zm is None
    # Pinned: polars rechunks the caller's frame in place while exporting. If
    # an upgrade stops doing that, FrameView.bind refuses multi-chunk streams
    # and this assertion says why.
    assert df.n_chunks("all") == [1, 1, 1]


def test_a_zero_row_frame_binds_with_n_zero():
    df = pl.DataFrame({"s": pl.Series([], dtype=pl.String), "f": pl.Series([], dtype=pl.Float64)})
    with _view(df, {"s": K.STR, "f": K.F64}) as fv:
        assert fv.n == 0
        (s, f), masks = fv.columns()
        assert s.shape == (0, 2) and f.shape == (0,) and masks == [None, None]


def test_a_million_long_strings_span_more_than_one_variadic_buffer():
    n = 1_000_000
    values = [f"merchant descriptor {i:07d}" for i in range(n)]       # 27 bytes: never inline
    df = pl.DataFrame({"s": values})
    with _view(df, {"s": K.STR}) as fv:
        desc = _describe(fv)[0]
        assert desc["n_variadic_buffers"] > 1, desc
        (spans,), _ = fv.columns()
        assert (spans[:, 1] == 27).all()
        for i in (0, 1, 4095, 4096, n // 2, 123_456, n - 1):
            assert ctypes.string_at(int(spans[i, 0]), 27) == values[i].encode()


# ---------------------------------------------------------------------------
# every dtype the kinds read natively
# ---------------------------------------------------------------------------

def test_every_dtype_of_the_ladder_lands_in_its_kind_without_a_cast():
    df = pl.DataFrame({
        "f64": pl.Series([1.5, None], dtype=pl.Float64),
        "f32": pl.Series([2.5, None], dtype=pl.Float32),
        "i8": pl.Series([-128, None], dtype=pl.Int8),
        "i16": pl.Series([-32768, None], dtype=pl.Int16),
        "i32": pl.Series([-(2 ** 31), None], dtype=pl.Int32),
        "i64": pl.Series([2 ** 62 + 1, None], dtype=pl.Int64),            # above 2**53: no float round trip
        "u8": pl.Series([255, None], dtype=pl.UInt8),
        "u16": pl.Series([65535, None], dtype=pl.UInt16),
        "u32": pl.Series([2 ** 32 - 1, None], dtype=pl.UInt32),
        "u64": pl.Series([2 ** 63 - 1, None], dtype=pl.UInt64),
        "bool": pl.Series([True, None], dtype=pl.Boolean),
        "date": pl.Series([date(2024, 2, 29), None], dtype=pl.Date),
        "dt": pl.Series([datetime(2024, 2, 29, 12, 34, 56, 789), None], dtype=pl.Datetime("us")),
        "dur": pl.Series([timedelta(days=1, seconds=5), None], dtype=pl.Duration("ms")),
        "time": pl.Series([time(12, 34, 56), None], dtype=pl.Time),
    })
    kinds = {c: K.F64 for c in ("f64", "f32")}
    kinds.update({c: K.I64 for c in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
                                     "date", "dt", "dur", "time")})
    kinds["bool"] = K.BOOL
    with _view(df, kinds) as fv:
        desc = {d["name"]: d for d in _describe(fv)}
        assert desc["f64"]["arrow_type"] == "double" and desc["f32"]["arrow_type"] == "float"
        assert desc["i64"]["arrow_type"] == "int64" and desc["u64"]["arrow_type"] == "uint64"
        assert desc["bool"]["arrow_type"] == "bool"
        # temporal types: their STORAGE is the integer the kernel loads
        assert desc["date"]["storage_type"] == "int32"
        assert desc["dt"]["storage_type"] == "int64"
        assert desc["dur"]["storage_type"] == "int64"
        assert desc["time"]["storage_type"] == "int64"
        values, masks = fv.columns()
        by = dict(zip(kinds, zip(values, masks)))
        assert [by[c][0][0] for c in ("f64", "f32")] == [1.5, 2.5]
        i64_cols = [c for c, k in kinds.items() if k is K.I64]
        assert [int(by[c][0][0]) for c in i64_cols] == [int(df[c].to_physical()[0]) for c in i64_cols]
        assert by["i64"][0][0] == 2 ** 62 + 1
        assert by["bool"][0][0]
        assert all(m.tolist() == [True, False] for _, m in by.values())
        assert all(np.isnan(by[c][0][1]) for c in ("f64", "f32"))
        assert [int(by[c][0][1]) for c in i64_cols] == [0] * len(i64_cols) and not by["bool"][0][1]


def test_nulls_per_kind_take_the_default():
    df = pl.DataFrame({
        "f": [None, 1.0], "i": [None, 2], "b": [None, True],
        "c": pl.Series([None, "k"], dtype=pl.Categorical), "s": [None, "s"],
    })
    kinds = {"f": K.F64, "i": K.I64, "b": K.BOOL, "c": K.CODE, "s": K.STR}
    with _view(df, kinds) as fv:
        (f, i, b, c, st), masks = fv.columns()
        assert np.isnan(f[0]) and i[0] == 0 and b[0] == False and c[0] == -1  # noqa: E712
        assert st[0].tolist() == [0, -1] and [m[0] for m in masks] == [False] * 5
        assert [m[1] for m in masks] == [True] * 5 and _strings(st)[1] == b"s"


def test_categorical_and_enum_expose_a_dictionary_view_of_the_right_length_and_index_type():
    df = pl.DataFrame({
        "c": pl.Series(["x", "y", None, "x"], dtype=pl.Categorical),
        "e": pl.Series(["lo", "hi", "lo", None], dtype=pl.Enum(["lo", "hi", "mid"])),
    })
    with _view(df, {"c": K.CODE, "e": K.CODE}) as fv:
        d = {x["name"]: x for x in _describe(fv)}
        assert d["c"]["arrow_type"] == "dictionary(uint32)<string_view>"
        assert d["c"]["storage_type"] == "uint32" and d["c"]["dictionary_length"] == 2
        assert d["e"]["storage_type"] == "uint8" and d["e"]["dictionary_length"] == 3
        assert d["c"]["dictionary_storage_type"] == d["e"]["dictionary_storage_type"] == "string_view"
        (c, e), (cm, em) = fv.columns()
        assert c.tolist() == [0, 1, -1, 0] and cm.tolist() == [True, True, False, True]  # dictionary indices, not polars' process-wide codes
        assert e.tolist() == [0, 1, 0, -1] and em.tolist() == [True, True, True, False]


# ---------------------------------------------------------------------------
# what is refused, and how it says so
# ---------------------------------------------------------------------------

def test_a_decimal_column_is_refused_with_the_frame_tier_cast_hint():
    df = pl.DataFrame({"d": pl.Series([Decimal("1.25")], dtype=pl.Decimal(10, 2))})
    fv = FrameView(FramePlan([("d", K.F64)], df.columns))
    with pytest.raises(ArrowKindError, match=r"column 'd' is Arrow decimal128\(10, 2\) but is declared F64.*frame tier"):
        fv.bind(df)
    assert not fv.bound                                               # the failed bind released the frame


def test_nested_columns_are_reported_not_crashed():
    df = pl.DataFrame({"l": [[1, 2], [3]], "st": [{"a": 1}, {"a": 2}]})
    # polars exports List as Arrow large_list; nanoarrow names it without its child
    with pytest.raises(ArrowKindError, match=r"column 'l' is Arrow (large_)?list.*split the kernel"):
        FrameView(FramePlan([("l", K.I64)], df.columns)).bind(df)
    with pytest.raises(ArrowKindError, match=r"column 'st' is Arrow struct.*split the kernel"):
        FrameView(FramePlan([("st", K.F64)], df.columns)).bind(df)


@pytest.mark.parametrize("column,kind,pattern", [
    ("f", K.I64, r"column 'f' is Arrow double but is declared I64"),          # the frame-tier cast case
    ("s", K.I64, r"column 's' is Arrow string_view but is declared I64"),
    ("s", K.CODE, r"column 's' is Arrow string_view but is declared CODE, which cannot read it\.$"),
    ("c", K.STR, r"dictionary\(uint32\)<string_view> but is declared STR, which cannot read it\.$"),
    ("c", K.I64, r"dictionary\(uint32\)<string_view> but is declared I64"),
    ("b", K.F64, r"column 'b' is Arrow bool but is declared F64"),
])
def test_a_kind_mismatch_names_the_column_the_arrow_type_and_the_kind(column, kind, pattern):
    df = pl.DataFrame({"f": [1.0], "s": ["a"], "c": pl.Series(["a"], dtype=pl.Categorical), "b": [True]})
    with pytest.raises(ArrowKindError, match=pattern):
        FrameView(FramePlan([(column, kind)], df.columns)).bind(df)


def test_frame_view_misuse_is_an_error_not_a_wrong_answer():
    df = pl.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(KeyError, match="no column"):
        FramePlan([("zz", K.F64)], df.columns)
    fv = FrameView(FramePlan([("a", K.F64)], df.columns))
    with pytest.raises(RuntimeError, match="not bound"):
        fv.columns()
    with pytest.raises(ValueError, match="differ from the plan"):
        fv.bind(df.select("b", "a"))                                  # same columns, different order
    fv.bind(pl.DataFrame({"a": [5.0], "b": [6.0]}))                   # rebinding releases the previous frame
    (a,), _ = fv.columns()
    assert a.tolist() == [5.0]
    fv.release()
    fv.release()                                                      # idempotent


# ---------------------------------------------------------------------------
# the address table: numba loads straight from the resolved (data, validity,
# offset) triples, no per-row C call (the design's V3 shape)
# ---------------------------------------------------------------------------

@njit
def _read_columns(addrs, n, out_f, out_i, out_b, valid_f):
    eight = np.uint64(8)
    three = np.uint64(3)
    seven = np.uint64(7)
    for i in range(n):
        u = np.uint64(i)
        out_f[i] = load_f64(addrs[0, 0] + eight * u)
        out_i[i] = load_i64(addrs[1, 0] + eight * u)
        j = addrs[2, 2] + u                                           # bool data is bit-indexed at offset + i
        out_b[i] = (load_u8(addrs[2, 0] + (j >> three)) >> (j & seven)) & np.uint8(1)
        v = addrs[0, 1]
        if v == np.uint64(0):
            valid_f[i] = 1
        else:
            jj = addrs[0, 2] + u
            valid_f[i] = (load_u8(v + (jj >> three)) >> (jj & seven)) & np.uint8(1)


@pytest.mark.parametrize("a,b", [(0, 8), (3, 8), (5, 7)])
def test_numba_loads_from_the_resolved_addresses_agree_with_polars(a, b):
    df = pl.DataFrame({
        "f": [None if i == 4 else float(i) for i in range(8)],
        "i": [i * 3 for i in range(8)],
        "b": [i % 3 == 0 for i in range(8)],
    })[a:b]
    with _view(df, {"f": K.F64, "i": K.I64, "b": K.BOOL}) as fv:
        n = fv.n
        out_f, out_i = np.empty(n, np.float64), np.empty(n, np.int64)
        out_b, valid_f = np.empty(n, np.uint8), np.empty(n, np.uint8)
        _read_columns(fv.addrs, n, out_f, out_i, out_b, valid_f)
    assert _nullable(out_f.tolist(), valid_f) == df["f"].to_list()
    assert out_i.tolist() == df["i"].to_list()
    assert [bool(x) for x in out_b] == df["b"].to_list()


# ---------------------------------------------------------------------------
# a cache=True kernel calling the shim through a pointer argument is a
# genuine disk-cache hit in a fresh process
# ---------------------------------------------------------------------------

_CACHE_CHILD = textwrap.dedent(
    """
    import contextlib, ctypes, io, json, warnings
    warnings.filterwarnings("ignore")
    import numpy as np, polars as pl
    from decikit.pipeline._engine.boundary._arrow._shim import GET_STRING_ADDR
    from decikit.pipeline._engine.boundary._arrow.kernels import string_spans
    from decikit.pipeline._engine.boundary._arrow.plan import FramePlan
    from decikit.pipeline._engine.boundary._arrow.view import FrameView
    from decikit.pipeline._engine.ir.decls import FeatureKind as K
    df = pl.DataFrame({"s": ["dog", None, "a much longer merchant descriptor"], "f": [1.0, None, 3.0]})
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        fv = FrameView(FramePlan([("s", K.STR), ("f", K.F64)], df.columns)).bind(df)
        (spans, f), (_, fm) = fv.columns()
        pairs = np.empty((fv.n, 2), np.int64)
        string_spans(np.uint64(GET_STRING_ADDR), np.uint64(fv.child_view("s")), 0, fv.n, pairs)
        lens = pairs[:, 1]
        strings = [None if ln < 0 else ctypes.string_at(int(a), int(ln)) for a, ln in spans.tolist()]
        fv.release()
    lines = log.getvalue().splitlines()
    print(json.dumps({
        "lens": lens.tolist(), "span_lens": spans[:, 1].tolist(),
        "strings": [None if s is None else s.decode() for s in strings],
        "f": [None if not ok else v for v, ok in zip(f.tolist(), fm.tolist())],
        "saved": [l.rsplit("/", 1)[-1] for l in lines if "[cache] data saved" in l],
        "loaded": [l.rsplit("/", 1)[-1] for l in lines if "[cache] data loaded" in l],
    }))
    """
)


def _run_child(code: str, tmp_path: Path, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["NUMBA_CACHE_DIR"] = str(tmp_path / "numba_cache")
    env["NUMBA_DEBUG_CACHE"] = "1"
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=600, check=False,
    )


def test_a_kernel_calling_the_shim_through_a_pointer_argument_is_a_genuine_cache_hit(tmp_path):
    def run():
        proc = _run_child(_CACHE_CHILD, tmp_path)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout.splitlines()[-1])

    cold, warm = run(), run()
    for r in (cold, warm):
        assert r["lens"] == r["span_lens"] == [3, -1, 33]
        assert r["strings"] == ["dog", None, "a much longer merchant descriptor"]
        assert r["f"] == [1.0, None, 3.0]
    ours = ("string_spans",)
    cold_saved = [n for n in cold["saved"] if any(k in n for k in ours)]
    warm_loaded = [n for n in warm["loaded"] if any(k in n for k in ours)]
    assert len(cold_saved) >= 1 and not [n for n in cold["loaded"] if any(k in n for k in ours)], cold
    assert len(warm_loaded) >= 1 and not [n for n in warm["saved"] if any(k in n for k in ours)], warm


# ---------------------------------------------------------------------------
# the artefact: what loaded, what it exports, where it came from
# ---------------------------------------------------------------------------

def test_diagnose_reports_the_loaded_shim_and_the_vendor_pin():
    d = arrow.diagnose()
    assert d["shim"] == "loaded" and d["nanoarrow"] == "0.9.0"
    assert d["vendor_pin"].startswith("nanoarrow 0.9.0 (apache-arrow-nanoarrow-0.9.0.tar.gz")
    assert d["vendor_manifest"] == "SHA512SUMS present"
    assert Path(d["extension"]).parent == _build.cache_dir() and Path(d["extension"]).name.startswith("shim-")
    assert d["python"] == platform.python_version() and d["platform"] == platform.platform()
    assert d["sizes"]["coldesc"] == 64 and d["sizes"]["plan"] == 16


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("nm") is None, reason="nm -D is an ELF check")
def test_the_shim_exports_only_its_own_functions_and_namespaced_nanoarrow():
    so = arrow.diagnose()["extension"]
    out = subprocess.run(["nm", "-D", "--defined-only", so], capture_output=True, text=True, check=True).stdout
    symbols = [line.split()[-1] for line in out.splitlines() if line.strip()]
    assert "sm_columns" in symbols and "sm_get_string" in symbols
    assert all(s.startswith(("sm_", "DecikitArrow")) for s in symbols), symbols


def test_the_vendored_nanoarrow_matches_its_manifest_and_the_header_matches_the_pin():
    vendor = Path(arrow.__file__).parent / "vendor"
    for line in (vendor / "SHA512SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha512((vendor / name).read_bytes()).hexdigest() == digest, name
    pin = (vendor / "VERSION").read_text().split()[1]
    assert f'#define NANOARROW_VERSION "{pin}"' in (vendor / "nanoarrow" / "nanoarrow.h").read_text()
    assert arrow.diagnose()["nanoarrow"] == pin


_MISSING_CHILD = textwrap.dedent(
    """
    import json
    import decikit.pipeline._engine.boundary._arrow as a
    d = a.diagnose()
    assert d["shim"] == "unavailable", d
    try:
        from decikit.pipeline._engine.boundary._arrow import view
    except ImportError as e:
        print(json.dumps({"error": str(e), "diagnose_error": d["error"]}))
    else:
        print(json.dumps({"error": None}))
    """
)


def test_no_c_compiler_is_one_clear_import_error_naming_platform_interpreter_and_cause(tmp_path):
    proc = _run_child(_MISSING_CHILD, tmp_path,
                      {"XDG_CACHE_HOME": str(tmp_path / "cache"), "CC": str(tmp_path / "no-such-cc")})
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout.splitlines()[-1])
    msg = got["error"]
    assert msg is not None and "could not be loaded" in msg
    assert platform.platform() in msg and platform.python_version() in msg and platform.machine() in msg
    assert "FileNotFoundError:" in msg and "no-such-cc" in msg
    assert "no pure-Python path" in msg and "C compiler" in msg
    assert got["diagnose_error"] == msg


_CORRUPT_CHILD = textwrap.dedent(
    """
    import json
    try:
        import decikit.pipeline._engine.boundary._arrow.view
    except ImportError as e:
        print(json.dumps({"error": str(e)}))
    else:
        print(json.dumps({"error": None}))
    """
)


def test_a_corrupt_cached_shim_reports_the_loader_error_rather_than_rebuilding(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    so = _build.build()
    assert so.parent == tmp_path / "cache" / "decikit" / "arrow-shim"
    so.write_bytes(b"not a shared object")
    proc = _run_child(_CORRUPT_CHILD, tmp_path, {"XDG_CACHE_HOME": str(tmp_path / "cache")})
    assert proc.returncode == 0, proc.stderr
    msg = json.loads(proc.stdout.splitlines()[-1])["error"]
    assert msg is not None and "could not be loaded" in msg and "OSError:" in msg and so.name in msg
    assert platform.platform() in msg and platform.python_version() in msg
