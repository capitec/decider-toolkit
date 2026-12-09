"""FrameView hands polars its buffers back when an import is refused, and keeps them while it reads them."""
from __future__ import annotations

import ctypes

import numpy as np
import polars as pl
import pytest

pytest.importorskip("decikit.pipeline._engine.boundary._arrow._shim", exc_type=ImportError, reason="the Arrow shim can't be built here (no C compiler)")

from decikit.pipeline._engine.boundary._arrow.plan import FramePlan  # noqa: E402
from decikit.pipeline._engine.boundary.errors import ArrowImportError  # noqa: E402
from decikit.pipeline._engine.boundary._arrow.view import _BORROW_ROWS, FrameView  # noqa: E402
from decikit.pipeline._engine.ir.decls import FeatureKind  # noqa: E402

SCHEMA_RELEASE, ARRAY_RELEASE = 56, 64   # byte offsets of `release` in ArrowSchema and ArrowArray


def test_a_refused_import_releases_the_exported_frame():
    series = pl.Series("items", [[{"a": None, "b": 1.0}]], dtype=pl.List(pl.Struct({"a": pl.Null, "b": pl.Float64})))
    fv = FrameView(FramePlan([], ("items",)))
    with pytest.raises(ArrowImportError):
        fv.bind(series.to_frame())
    for buf, at in ((fv._schema, SCHEMA_RELEASE), (fv._array, ARRAY_RELEASE)):
        assert ctypes.c_void_p.from_buffer(buf, at).value is None


def test_reading_a_bound_frame_twice_keeps_one_live_owner_for_every_borrowed_column():
    # A freed buffer shows only as garbage or a crash, so this checks who owns it.
    df = pl.DataFrame({"f": np.arange(_BORROW_ROWS, dtype=np.float64)})
    fv = FrameView(FramePlan([("f", FeatureKind.F64)], df.columns)).bind(df)
    (first,), _ = fv.columns()
    (second,), _ = fv.columns()
    assert first.base.owner is second.base.owner is fv._owner
    assert ctypes.c_void_p.from_buffer(fv._owner.array, ARRAY_RELEASE).value is not None
    fv.release()
