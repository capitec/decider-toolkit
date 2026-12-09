from __future__ import annotations

import ctypes

import numpy as np

from decikit.pipeline._engine.boundary._arrow import _shim
from decikit.pipeline._engine.boundary._arrow._shim import STORAGE_TYPE_NAMES, lib, stream_pointer
from decikit.pipeline._engine.boundary._arrow.plan import CODE, STR, ArrowImportError, ArrowKindError, FramePlan
from decikit.pipeline._engine.ir.decls import KIND_DTYPES, FeatureKind


class _Plan(ctypes.Structure):
    _fields_ = [("ncols", ctypes.c_int32), ("_pad", ctypes.c_int32), ("cols", ctypes.c_void_p)]


assert ctypes.sizeof(_Plan) == _shim.PLAN_SIZE, (ctypes.sizeof(_Plan), _shim.PLAN_SIZE)


_BORROW_ROWS = 4096


class _Export:
    # Takes over an exported Arrow array, so the columns read in place from it keep it alive.
    __slots__ = ("array",)

    def __init__(self, src: int) -> None:
        self.array = ctypes.create_string_buffer(_shim.ARRAY_SIZE)
        lib.sm_array_move(src, ctypes.addressof(self.array))

    def __del__(self, release=lib.sm_array_release) -> None:
        release(ctypes.addressof(self.array))


class _Borrowed:
    # A read-only numpy view of `n` values at `addr`, holding what owns them.
    __slots__ = ("__array_interface__", "owner")

    def __init__(self, addr: int, n: int, dtype: np.dtype, owner: _Export) -> None:
        self.__array_interface__ = {"data": (addr, True), "shape": (n,), "typestr": dtype.str, "version": 3}
        self.owner = owner


class FrameView:
    """Reusable import state for one `FramePlan`: binds one polars frame at a time.

    `bind(df)` exports the whole frame once and resolves every declared column;
    `columns()` reads them. STR spans point into polars' memory and dangle after
    `release()`. Not thread-safe: use one view per thread.

    Examples
    --------
    ```python
    with FrameView(FramePlan([("income", FeatureKind.F64)], df.columns)).bind(df) as fv:
        (income,), (valid,) = fv.columns()
    ```
    """

    def __init__(self, plan: FramePlan) -> None:
        self.plan = plan
        n = plan.ncols
        self._schema = ctypes.create_string_buffer(_shim.SCHEMA_SIZE)
        self._array = ctypes.create_string_buffer(_shim.ARRAY_SIZE)
        self._array2 = ctypes.create_string_buffer(_shim.ARRAY_SIZE)
        self._view = ctypes.create_string_buffer(_shim.VIEW_SIZE)
        self._err = ctypes.create_string_buffer(_shim.ERR_SIZE)
        self._p = tuple(ctypes.addressof(b) for b in
                        (self._schema, self._array, self._array2, self._view, self._err))
        self._cols = ctypes.create_string_buffer(_shim.COLDESC_SIZE * max(n, 1))
        self._plan = _Plan(n, 0, ctypes.addressof(self._cols))
        # Per column: (data address advanced by offset, validity address, offset, child view).
        self.addrs = np.zeros((max(n, 1), 4), dtype=np.uint64)
        self.plan_addr: int = ctypes.addressof(self._plan)
        self._resolve_args = (*plan.addresses, n, self.plan_addr, self.addrs.ctypes.data)
        self.n = 0
        self._capsule = None
        self._owner: _Export | None = None
        self.bound = False

    def bind(self, df) -> FrameView:
        """Export `df` and resolve every declared column; `ArrowKindError` names a column its kind can't read.

        polars rechunks the exported frame in place, so a multi-chunk frame arrives as one chunk.
        """
        if self.bound:
            self.release()
        plan = self.plan
        if tuple(df.columns) != plan.columns:
            raise ValueError(
                f"frame columns {list(df.columns)!r} differ from the plan's "
                f"{list(plan.columns)!r}; build a FramePlan for this frame's schema"
            )
        capsule = df.__arrow_c_stream__()
        s, a, a2, v, e = self._p
        rc = lib.sm_import_frame(stream_pointer(capsule), s, a, a2, v, e)
        if rc < 0:
            message = lib.sm_error_message(e).decode()
            lib.sm_release(s, a, a2, v)
            raise ArrowImportError(f"sm_import_frame rc={rc}: {message}")
        self._capsule = capsule
        self.bound = True
        if rc == 1:
            self.release()
            # ponytail: polars always sends one chunk; read each chunk if a polars upgrade stops that.
            raise ArrowImportError("the Arrow stream has more than one chunk; rechunk the frame first")
        self._resolve(v)
        self.n = df.height
        return self

    def _resolve(self, view_addr: int) -> None:
        rc = lib.sm_resolve_all(view_addr, *self._resolve_args)
        if rc == 0:
            return
        plan = self.plan
        c = -rc - 1
        name, kind = plan.names[c], FeatureKind(int(plan.kinds[c]))
        arrow_type = self.arrow_type(name)
        self.release()
        err = ArrowKindError(_mismatch_message(name, kind, arrow_type))
        err.column, err.kind, err.arrow_type = name, kind, arrow_type
        raise err

    def release(self) -> None:
        """Hand polars its buffers back. Idempotent."""
        if not self.bound:
            return
        lib.sm_release(*self._p[:4])
        self._owner = None
        self._capsule = None
        self.bound = False
        self.n = 0

    def __enter__(self) -> FrameView:
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def arrow_type(self, name: str) -> str:
        """nanoarrow's rendering of a column's Arrow type, e.g. `"string_view"` or `"decimal128(38, 2)"`."""
        self._require_bound()
        buf = ctypes.create_string_buffer(256)
        lib.sm_schema_child_to_string(self._p[0], self.plan.columns.index(name), ctypes.addressof(buf), 256)
        return buf.value.decode()

    def child_view(self, name: str) -> int:
        """Address of a column's `ArrowArrayView`, the view argument of `call_get_string`."""
        self._require_bound()
        return lib.sm_view_child(self._p[3], self.plan.columns.index(name))

    def dictionary(self, name: str) -> tuple[str | None, ...] | None:
        """The exported dictionary of a Categorical/Enum column in index order, or `None`.

        A CODE value indexes this, not `Series.cat.get_categories()`: polars'
        physical codes are process-global but its Arrow export carries a
        per-batch dictionary.
        """
        self._require_bound()
        d = lib.sm_view_dictionary(self.child_view(name))
        if not d:
            return None
        p = ctypes.c_void_p()
        out = []
        for i in range(lib.sm_view_length(d)):
            ln = lib.sm_get_string(d, i, ctypes.byref(p))
            out.append(None if ln < 0 else ctypes.string_at(p.value, ln).decode("utf-8"))
        return tuple(out)

    def describe(self) -> list[dict]:
        """One record per declared column: Arrow and storage type, kind, slot, offset, nulls, dictionary."""
        self._require_bound()
        out = []
        for c, name in enumerate(self.plan.names):
            v = self.child_view(name)
            d = lib.sm_view_dictionary(v)
            out.append({
                "name": name,
                "arrow_type": self.arrow_type(name),
                "storage_type": STORAGE_TYPE_NAMES.get(lib.sm_view_storage_type(v), "?"),
                "kind": FeatureKind(int(self.plan.kinds[c])).name,
                "slot": int(self.plan.slots[c]),
                "offset": lib.sm_view_offset(v),
                "length": lib.sm_view_length(v),
                "null_count": lib.sm_view_null_count(v),
                "has_validity": bool(lib.sm_view_has_validity(v)),
                "n_variadic_buffers": lib.sm_view_n_variadic_buffers(v),
                "dictionary_length": lib.sm_view_length(d) if d else None,
                "dictionary_storage_type": (STORAGE_TYPE_NAMES.get(lib.sm_view_storage_type(d), "?")
                                            if d else None),
            })
        return out

    def columns(self) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
        """Every declared column in plan order, and each one's validity mask (`None` when it has no nulls).

        One C call for the whole frame. Values are read-only and C-contiguous,
        in the kind's dtype; a STR column is an `(n, 2)` table of spans. A
        large column already in the kind's dtype, with no nulls, is not
        copied: it is a view of the exported buffer, which it keeps alive.
        """
        self._require_bound()
        n, plan = self.n, self.plan
        nc = plan.ncols
        # One allocation and one C call: a numpy call costs about a microsecond.
        buf = np.empty(24 * nc + n * plan.row_bytes, np.uint8)
        # Below this a copy is cheaper than wrapping a buffer.
        borrow = n >= _BORROW_ROWS
        lib.sm_columns(self.plan_addr, n, buf.ctypes.data, borrow)
        header = np.frombuffer(buf, np.int64, 3 * nc).tolist()
        valid_at = len(buf) - nc * n
        # Masks stay writeable (a run writes a row subset's nulls into them); values don't.
        masks = [np.frombuffer(buf, np.bool_, n, valid_at + c * n) if header[c] else None for c in range(nc)]
        buf.flags.writeable = False
        values = []
        for c, (kind, _) in enumerate(plan.places):
            dtype = KIND_DTYPES[kind]
            if header[2 * nc + c]:
                # One owner per bind, held by the view too, so every read stays valid until release().
                self._owner = self._owner or _Export(self._p[1])
                values.append(np.asarray(_Borrowed(header[2 * nc + c], n, dtype, self._owner)))
            elif kind == STR:
                values.append(np.ndarray((n, 2), dtype, buf, header[nc + c]))
            else:
                values.append(np.frombuffer(buf, dtype, n, header[nc + c]))
        return values, masks

    def _require_bound(self) -> None:
        if not self.bound:
            raise RuntimeError("FrameView is not bound to a frame; call bind(df) first")


def _mismatch_message(name: str, kind: FeatureKind, arrow_type: str) -> str:
    hint = ""
    if arrow_type.startswith("decimal"):
        hint = " Cast Decimal to a scaled integer in the frame tier before the boundary."
    elif arrow_type.startswith(("list", "struct", "fixed_size_list", "large_list", "map")):
        hint = " Nested columns do not enter the kernel; split the kernel around them."
    elif arrow_type.startswith("dictionary") and kind is STR:
        hint = " A Categorical/Enum column is read by its dictionary codes; declare it `str` (CODE)."
    elif arrow_type.startswith(("string", "large_string")) and kind is CODE:
        hint = " A String column is a STR feature; CODE is a dictionary index."
    return f"column {name!r} is Arrow {arrow_type} but is declared {kind.name}, which cannot read it.{hint}"
