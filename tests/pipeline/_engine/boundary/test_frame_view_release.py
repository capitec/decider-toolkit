"""FrameView hands polars its buffers back when an import is refused."""
from __future__ import annotations

import ctypes

import polars as pl
import pytest

pytest.importorskip("decikit.pipeline._engine.boundary._arrow._shim", exc_type=ImportError, reason="the Arrow shim can't be built here (no C compiler)")

from decikit.pipeline._engine.boundary._arrow.plan import ArrowImportError, FramePlan  # noqa: E402
from decikit.pipeline._engine.boundary._arrow.view import FrameView  # noqa: E402

SCHEMA_RELEASE, ARRAY_RELEASE = 56, 64   # byte offsets of `release` in ArrowSchema and ArrowArray


def test_a_refused_import_releases_the_exported_frame():
    series = pl.Series("items", [[{"a": None, "b": 1.0}]], dtype=pl.List(pl.Struct({"a": pl.Null, "b": pl.Float64})))
    fv = FrameView(FramePlan([], ("items",)))
    with pytest.raises(ArrowImportError):
        fv.bind(series.to_frame())
    for buf, at in ((fv._schema, SCHEMA_RELEASE), (fv._array, ARRAY_RELEASE)):
        assert ctypes.c_void_p.from_buffer(buf, at).value is None
