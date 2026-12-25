from __future__ import annotations

import copy
from itertools import repeat
from typing import Any, Callable, Iterator, Mapping

import numpy as np
import polars as pl

from decikit.pipeline._engine.boundary.dtypes import decimal_mantissa
from decikit.pipeline._engine.boundary.errors import ArrowKindError
from decikit.pipeline._engine.boundary.whole import check_series, int64_array, refuse_text, row_input
from decikit.exceptions import MissingInputError
from decikit.pipeline._engine.compile.declared import check_output
from decikit.pipeline._engine.compile.rows import build_rows, rows_needs_no_fill
from decikit.pipeline._engine.compile.structs import check_fields
from decikit.pipeline._engine.ir.decls import TYPED, Input, NullPolicy, base_annotation, stored_fill
from decikit.pipeline._engine.params.validate import _local_view
from decikit.pipeline._engine.run.params import RunParams
from decikit.pipeline._engine.run.representations import span_objects
from decikit.pipeline._engine.run.runners.base import Checkpoint
from decikit.pipeline._engine.run.state import State, all_set, dtype_of, fill_missing, from_series, record_value
from decikit.pipeline._engine.trace.envelope import Kind
from decikit.pipeline._engine.trace.sink import ByRecord
from decikit.pipeline._engine.types import (Representation, columnar_item, decimal_boxer, decimal_scale, item_schema,
                                   raw_values, representation_for)
from decikit.pipeline._engine.wiring.plan import Branch, Call, Loop, Plan, Resolved, ScatterGather, Sequence, NodeVersion
from decikit.types.nested import struct_item

# Below this many exploded elements the polars explode+gather (about ten lazy collects, each with
# Python/Rust round-trip overhead) costs more than the per-element Python loop it replaces.
_SCATTER_ELEMENTS = 1024
_PID = "__decikit_scatter_pid__"


class _Context:
    # What one call needs besides the plan: its trace sink, the sink's step table, and the runner's
    # compiled snapshot (none for the interpreted runner). Nothing per call lives on the runner.
    # A slotted class, not a NamedTuple: it is built on every call, and this is twice as fast.
    __slots__ = ("trace", "table", "compiled", "quiet")

    def __init__(self, trace: Any, table: Any, compiled: Any, quiet: bool = False):
        self.trace = trace
        self.table = table
        self.compiled = compiled
        self.quiet = quiet


def _item_scope(scope: _Scope, elem_state: State, fields: list, record_of: np.ndarray) -> _Scope:
    ctx = scope.ctx
    if ctx.trace is not None:
        ctx = _Context(ByRecord(ctx.trace, record_of), ctx.table, ctx.compiled, ctx.quiet)
    return _Scope(None, elem_state.frame, {name: v for name, v in fields}, ctx)


class _Scope:
    """The rows a node runs on, the frame a frame step sees on them, and the names in sight."""

    __slots__ = ("rows", "base", "names", "ctx", "arm", "iteration")

    def __init__(self, rows: np.ndarray | None, base: pl.DataFrame, names: dict[str, NodeVersion], ctx: _Context,
                 arm: int | None = None, iteration: int | None = None):
        self.rows = rows
        self.base = base
        self.names = names
        self.ctx = ctx
        self.arm = arm
        self.iteration = iteration

    def count(self, n: int) -> int:
        return n if self.rows is None else len(self.rows)

    def child(self, keep: np.ndarray | None = None) -> _Scope:
        if keep is None:
            return _Scope(self.rows, self.base, dict(self.names), self.ctx, self.arm, self.iteration)
        rows = np.flatnonzero(keep) if self.rows is None else self.rows[keep]
        base = self.base.filter(pl.Series(keep)) if self.base.width else self.base
        return _Scope(rows, base, dict(self.names), self.ctx, self.arm, self.iteration)

    def checkpoint(self, origin, when: str) -> Checkpoint | None:
        # A run nobody steps through yields `None`: building the object is a tenth of a one-record run.
        return None if self.ctx.quiet else Checkpoint(origin, when, self.arm, self.iteration, self.rows)


class InterpretedRunner:
    """Runs every node in plain Python, row by row; row nodes call their Python `reference`.

    `visit` is called with each locator a row node's `reference` reports (a
    tree's internal nodes); set it to watch them.

    Examples
    --------
    ```python
    for checkpoint in InterpretedRunner().iterate(plan, state, params):
        ...
    ```
    """

    # Nodes to pass over as already run, each with the versions it passes on; their values are in the
    # state already. A debug session sets it while it replays a run up to an edit.
    skip: dict[Resolved, list[NodeVersion]] = {}

    def __init__(self) -> None:
        self.visit: Callable[[str], None] = _ignore

    def iterate(self, plan: Plan, state: State, params: RunParams, trace=None, table=None,
                quiet: bool = False) -> Iterator[Checkpoint]:
        # Not a generator itself: one generator frame less per checkpoint on the single-record path.
        return self._drive(state, params, _Context(trace, table, None, quiet), plan)

    def _drive(self, state: State, params: RunParams, ctx: _Context, plan: Plan) -> Iterator[Checkpoint]:
        root = _Scope(None, state.frame, {}, ctx)
        yield from self._node(plan.root, state, params, root)
        state.frame = root.base

    def _node(self, r: Resolved, state: State, params: RunParams, scope: _Scope) -> Iterator[Checkpoint]:
        if self.skip and (passed := self.skip.get(r)) is not None:
            scope.names.update((v.name, v) for v in passed)
            return
        origin = r.node.origin
        yield scope.checkpoint(origin, "before")
        if isinstance(r, Call):
            self._call(r, state, params, scope)
        elif isinstance(r, Sequence):
            yield from self._sequence(r, state, params, scope)
        elif isinstance(r, Branch):
            yield from self._branch(r, state, params, scope)
        elif isinstance(r, Loop):
            yield from self._loop(r, state, params, scope)
        else:
            yield from self._scatter_gather(r, state, params, scope)
        yield scope.checkpoint(origin, "after")

    def _sequence(self, seq: Sequence, state: State, params: RunParams, scope: _Scope) -> Iterator[Checkpoint]:
        for child in seq.children:
            yield from self._node(child, state, params, scope)

    def _call(self, call: Call, state: State, params: RunParams, scope: _Scope) -> None:
        node = call.node
        m = scope.count(state.n)
        bundle = params.bundle(call.id, m)
        if node.kind == "frame":
            return _frame(call, state, scope, bundle)
        # Plain Python scalars, not numpy ones: `x / 0.0` must raise here as it does in a kernel.
        cols = [_argument(state, v, i, scope.rows, node.origin.path, node.kind).tolist()
                for i, v in zip(node.inputs, call.reads)]
        in_codecs, param_codecs, out_codecs = call.codecs
        boxes = [c.decode for c in in_codecs]
        param_boxes = [c.decode for c in param_codecs]
        if node.kind == "scalar" and (any(boxes) or any(param_boxes)):
            # A Decimal input or param reaches the step as a Decimal, not its int64.
            cols = [list(map(box, col)) if box else col for box, col in zip(boxes, cols)]
            bundle = tuple(box(b) if box else b for box, b in zip(param_boxes, bundle))
        rows = zip(*cols) if cols else repeat((), m)
        results: list = []
        append = results.append
        try:
            if node.kind == "scalar":
                args = [i.arg for i in node.inputs]
                fixed = {**dict(node.consts), **{d.arg: b for d, b in zip(node.params, bundle)}}
                for row in rows:
                    append(node.fn(**dict(zip(args, row)), **fixed))
            else:
                consts = tuple(v for _, v in node.consts)
                if node.reference is not None:
                    for row in rows:
                        append(node.reference(row, bundle, consts, self.visit))
                else:
                    for row in rows:
                        append(node.fn(row, bundle, consts))
        except Exception as e:
            k = len(results)
            e.add_note(f"in step {node.origin.path}, row {k if scope.rows is None else int(scope.rows[k])}")
            raise
        if node.kind == "scalar" and len(node.outputs) == 1:
            results = [(r,) for r in results]
        columns = list(zip(*results)) if results else [()] * len(node.outputs)
        if len(columns) != len(node.outputs):
            raise ValueError(f"{node.origin.path}: returned {len(columns)} values per row, "
                             f"but declares {len(node.outputs)} outputs")
        for v, out, codec, values in zip(call.writes, node.outputs, out_codecs, columns):
            if node.kind == "scalar":
                check_output(node.origin.path, out, values, scope.rows)
            values = tuple(map(codec.encode, values))
            row = scope.rows
            array, valid = _array(values, dtype_of(base_annotation(out.annotation)),
                                  lambda k: f"step '{node.origin.path}' output '{v.name}'"
                                  + (f" (row {k if row is None else int(row[k])})" if m > 1 else ""))
            state.write(v, array, scope.rows, valid)
            scope.names[v.name] = v
        _emit_rows(Kind.STEP, node.origin, scope, m, step=call.id + 1)

    def _branch(self, branch: Branch, state: State, params: RunParams, scope: _Scope) -> Iterator[Checkpoint]:
        cond = scope.child()
        yield from self._node(branch.condition, state, params, cond)
        picked, valid = state.read(branch.condition.writes[0], scope.rows)
        arm = np.where(picked, 0, 1) if picked.dtype == bool else picked.astype(np.int64)
        if valid is not None and not valid.all():
            if branch.node.null_arm is None:
                raise ValueError(f"branch {branch.node.origin.path}: the condition was null on "
                                 f"{int((~valid).sum())} row(s), which matches no arm; "
                                 "set null_handling= on the branch to route them")
            arm = np.where(valid, arm, branch.node.null_arm)
        n_arms = len(branch.arms)
        bad = (arm < 0) | (arm >= n_arms)
        if bad.any():
            raise ValueError(f"branch {branch.node.origin.path}: the condition picked arm "
                             f"{int(arm[bad][0])} on {int(bad.sum())} row(s), but there are {n_arms} arms")
        taken = []
        for k, resolved in enumerate(branch.arms):
            keep = arm == k
            if not keep.any():
                continue
            inner = cond.child(keep)
            inner.arm = k
            _emit_rows(Kind.BRANCH_ARM, branch.node.origin, inner, len(inner.rows))
            yield from self._node(resolved, state, params, inner)
            taken.append((k, inner.rows))
        for merge in branch.merges:
            for k, rows in taken:
                source = merge.arms[k] or merge.prior
                values, valid = state.read(source, rows)
                state.write(merge.version, values, rows, valid)
            scope.names[merge.version.name] = merge.version

    def _loop(self, loop: Loop, state: State, params: RunParams, scope: _Scope) -> Iterator[Checkpoint]:
        active = scope.child()
        for carry in loop.carries:
            values, valid = state.read(carry.initial, scope.rows)
            # Copies: later iterations write into the carried array and mask in place.
            state.write(carry.version, values.copy(), scope.rows, None if valid is None else valid.copy())
            active.names[carry.version.name] = carry.version
        # ponytail: rows still looping at max_iterations stop silently; raise or flag them if that hides bugs.
        for i in range(1, loop.node.max_iterations + 1):
            active.iteration = i
            _emit_rows(Kind.LOOP_ITERATION, loop.node.origin, active, active.count(state.n))
            cond = active.child()
            yield from self._node(loop.condition, state, params, cond)
            going, _ = state.read(loop.condition.writes[0], active.rows)
            going = going.astype(bool)
            if not going.any():
                break
            active = active.child(going)
            yield from self._node(loop.body, state, params, active)
            for carry in loop.carries:
                values, valid = state.read(carry.last, active.rows)
                state.write(carry.version, values, active.rows, valid)
        for carry in loop.carries:
            scope.names[carry.version.name] = carry.version

    def _scatter_gather(self, sg: ScatterGather, state: State, params: RunParams, scope: _Scope) -> Iterator[Checkpoint]:
        node = sg.node
        src = state.source(sg.column) if scope.rows is None else None
        if (src is not None and len(src) > 1 and isinstance(src.dtype, pl.List)
                and isinstance(src.dtype.inner, pl.Struct)
                and (src.list.len().sum() or 0) >= _SCATTER_ELEMENTS):
            yield from self._scatter_gather_vectorized(sg, state, params, scope, src)
            return
        lists, _ = state.read(sg.column, scope.rows)
        names = [name for name, _ in sg.fields]
        # A null element is an item whose fields are all null, as the vectorised explode reads it.
        lists = [None if row is None else [dict.fromkeys(names) if item is None else item for item in row]
                 for row in lists]
        # Explode the lists (one per row in scope) into flat per-field element arrays.
        offsets = [0]
        flat = {name: [] for name in names}
        for row_list in lists:
            items = row_list or ()
            for item in items:
                for name in names:
                    flat[name].append(item.get(name))
            offsets.append(offsets[-1] + len(items))
        elem_state = State(state.plan, pl.DataFrame(), offsets[-1])
        for (name, v) in sg.fields:
            values, dtype = tuple(raw_values(v.annotation, flat[name])), dtype_of(base_annotation(v.annotation))
            subject = lambda k: f"item field '{name}' of {node.origin.path}"
            if dtype != object:
                refuse_text(values, dtype, subject)
            values, valid = _array(values, dtype, subject)
            elem_state.write(v, values, valid=valid)
        parents = np.arange(state.n) if scope.rows is None else scope.rows
        elem_scope = _item_scope(scope, elem_state, sg.fields, np.repeat(parents, np.diff(offsets)))
        # A child doc forwards the hoisted params from this node's path into the body's nested paths.
        child_params = _forward_params(params, node.origin.path, node.hoist) if node.params else params
        yield from self._node(sg.body, elem_state, child_params, elem_scope)
        # Gather the body's writes back into a list column, one enriched list per row.
        written = [(v.name, _item_values(elem_state, v)) for v in sg.new_fields]
        out_lists = np.empty(len(lists), object)
        for r, row in enumerate(lists):
            out_lists[r] = out = [dict(item) for item in row or ()]
            for k, enriched in enumerate(out, offsets[r]):
                for name, col in written:
                    enriched[name] = col[k]
        state.write(sg.out, out_lists, scope.rows)
        scope.names[sg.out.name] = sg.out

    def _scatter_gather_vectorized(self, sg: ScatterGather, state: State, params: RunParams,
                                   scope: _Scope, src: pl.Series) -> Iterator[Checkpoint]:
        node = sg.node
        col = src.name
        idx = src.to_frame().with_row_index(_PID)
        exploded = (idx.filter(pl.col(col).list.len().fill_null(0) > 0)
                    .explode(col).unnest(col))
        elem_state = State(state.plan, pl.DataFrame(), exploded.height)
        for (name, v) in sg.fields:
            scale = decimal_scale(v.annotation)
            column = exploded.get_column(name)
            values, valid = from_series(column if scale is None else decimal_mantissa(column, scale))
            dtype = dtype_of(base_annotation(v.annotation))
            if values.dtype != dtype:
                if values.dtype == object:
                    refuse_text(values, dtype, lambda k: f"item field '{name}' of {node.origin.path}")
                if dtype == np.int64 and (column.dtype.is_float() or column.dtype == pl.Decimal):
                    check_series(column)
                values = values.astype(dtype)
            elem_state.write(v, values, valid=valid)
        elem_scope = _item_scope(scope, elem_state, sg.fields, exploded.get_column(_PID).to_numpy())
        child_params = _forward_params(params, node.origin.path, node.hoist) if node.params else params
        yield from self._node(sg.body, elem_state, child_params, elem_scope)
        # Gather: one enriched struct per element, grouped back into a list per parent row.
        result = exploded.with_columns([elem_state.column(v.name, v) for v in sg.new_fields])
        struct = pl.struct([c for c in result.columns if c != _PID])
        grouped = (result.select(_PID, struct.alias(col)).group_by(_PID, maintain_order=True)
                   .agg(pl.col(col)))
        joined = idx.select(_PID).join(grouped, on=_PID, how="left")
        series = joined.get_column(col).fill_null([])
        out_lists, _ = from_series(series)
        state.write(sg.out, out_lists, scope.rows)
        # Keep the gathered Series too, so downstream reads (the output frame, a `Columnar[Item]`
        # step) use its Arrow buffers instead of rebuilding them from the Python objects.
        state._sources[sg.out.id] = (out_lists, series)
        scope.names[sg.out.name] = sg.out


def _ignore(locator: str) -> None:
    pass


def _item_values(state: State, v: NodeVersion) -> list:
    # Each item's value of `v` as a step returns it: None where null, a Decimal boxed, a record a dict.
    values, valid = state.read(v)
    box = decimal_boxer(v.annotation) or (lambda x: record_value(x, v.annotation))
    return [None if valid is not None and not valid[k] else box(x) for k, x in enumerate(values.tolist())]


def _forward_params(params: RunParams, node_path: str, hoist: tuple[tuple[str, str], ...]) -> RunParams:
    # A child body's steps read params at their own nested paths; hoisting surfaces them at the
    # node's path in the document, so forward each hoisted value down into the child path it feeds.
    local = _local_view(params.doc, node_path)
    if not isinstance(local, Mapping) or not local:
        return params
    doc = copy.deepcopy(dict(params.doc))
    for name, child_path in hoist:
        if name not in local:
            continue
        target: Any = doc
        for part in child_path.split("/"):
            target = target.setdefault(part, {})
        target[name] = local[name]
    return RunParams(params.nodes, doc, params.cache, params.lazy)


def _argument(state: State, version: NodeVersion, decl: Input, rows: np.ndarray | None, path: str,
              node_kind: str = "scalar") -> np.ndarray:
    values, valid = state.read(version, None)
    span = encoded = False
    item = columnar_item(decl.annotation) if values.dtype == object else None
    if values.dtype == object:
        if item is not None:
            schema = item_schema(item)
            values = state.representation(version, ("rows", schema),
                                          lambda v, s, a: build_rows(v, schema, s, a))
        elif (struct := struct_item(decl.annotation)) is not None:
            check_fields(item_schema(struct), values, decl.name)
        elif base_annotation(decl.annotation) in (str, bytes):
            # Never the row-only span/code shape here: interpreted trees keep real str/bytes values.
            kind = representation_for(decl.annotation, row=False)
            # A `Text` answers what a compiled span answers, so both modes agree.
            span = kind is Representation.RAW_BYTES
            if span:
                values = state.representation(version, (kind, "objects"),
                                              lambda v, s, a: _string_input(decl.name, span_objects, v))
            elif kind is Representation.SEMANTIC_BYTES and node_kind == "scalar":
                # `bytes` declares how a step reads a string column: as its UTF-8 bytes. A tree
                # matches on the strings themselves, so only a scalar step is given the bytes.
                encoded = True
                values = state.representation(version, (kind, "encoded"),
                                              lambda v, s, a: _string_input(decl.name, _encoded, v))
    if rows is not None:
        values = values[rows]
        valid = None if valid is None else valid[rows]
    if node_kind == "row" and (dtype := _row_dtype(decl)) is not None and (values.dtype != dtype or dtype == object):
        values = row_input(values, valid, dtype, decl.name, path)
    if valid is None or all_set(valid):
        return values
    missing = ~valid
    if decl.null_policy is NullPolicy.REQUIRED:
        raise MissingInputError(decl.name, path, int(missing.sum()), len(valid), absent=_absent(state, version))
    if span:
        if decl.null_policy is NullPolicy.MISSING_AS:
            return span_objects([s.text for s in values], decl.fill, missing)
        # A null span carries its own -1 length, which None would lose.
        return values
    if decl.null_policy is NullPolicy.MISSING_AS:
        # A null row of a `Columnar[...]` input already reads as a row with no items. A `bytes` input's
        # fill is read as bytes too, as the compiled engines read it.
        fill = _string_input(decl.name, _encoded, [stored_fill(decl)])[0] if encoded else stored_fill(decl)
        return values if rows_needs_no_fill(decl, item is not None) else fill_missing(values, valid, fill)
    values = values.astype(object)
    values[missing] = None
    return values


def _row_dtype(decl: Input) -> np.dtype | None:
    # The dtype a tree or table finds its input in, object for text; `None` for a scorecard's text levels, which
    # also match numbers.
    t = base_annotation(decl.annotation)
    return dtype_of(t) if t in (*TYPED, bytes) else None


def _string_input(name: str, convert: Callable[..., np.ndarray], *args: Any) -> np.ndarray:
    # A value a string read cannot take (bytes where text is read, a number) names the input it came from.
    try:
        return convert(*args)
    except TypeError as e:
        raise ArrowKindError(f"'{name}' is a string input: {e}") from None


def _encoded(values: np.ndarray) -> np.ndarray:
    return np.array([v if v is None or isinstance(v, bytes) else str.encode(v) for v in values], object)


def _absent(state: State, version: NodeVersion) -> bool:
    # A state stores every input column it was given, so one never written was absent.
    return version.producer is None and version.id not in state.values


def _array(values: tuple, dtype: np.dtype, subject: Callable[[int], str]) -> tuple[np.ndarray, np.ndarray | None]:
    # A step returning None writes a null, which later readers see through their null policy.
    valid = np.array([x is not None for x in values], bool)
    if all_set(valid):
        valid = None
    elif dtype != object:
        values = tuple(0 if x is None else x for x in values)
    if dtype == np.int64:
        return int64_array(list(values), subject), valid
    if dtype != object:
        return np.array(values, dtype), valid
    # Element by element, so a tuple or list value stays one element.
    return np.fromiter(values, object, len(values)), valid


def _emit_rows(kind: Kind, origin, scope: _Scope, m: int, *, step: int = 0) -> None:
    trace = scope.ctx.trace
    if trace is None:
        return
    rows = scope.rows
    for r in range(m):
        trace.emit(kind, origin, step=step, arm=scope.arm, iteration=scope.iteration,
                   record=r if rows is None else int(rows[r]))


def _frame(call: Call, state: State, scope: _Scope, bundle: tuple) -> None:
    node = call.node
    path = node.origin.path
    df = state.frame_of(scope.base, scope.names, scope.rows)
    try:
        out = node.fn(df, **{d.arg: b for d, b in zip(node.params, bundle)})
    except Exception as e:
        e.add_note(f"in frame step {path}")
        raise
    if not isinstance(out, pl.DataFrame):
        raise TypeError(f"frame step {path} returned {type(out).__name__}, not a polars DataFrame")
    if out.height != df.height:
        raise ValueError(f"frame step {path} returned {out.height} rows for {df.height}; "
                         "frame steps must keep every row, in order")
    missing = [v.name for v in call.writes if v.name not in out.columns]
    if missing:
        raise ValueError(f"frame step {path} returned no column {missing[0]!r}, which "
                         f"{'it declares' if node.outputs is not None else 'later steps read'}; "
                         f"it returned {out.columns}")
    for v in call.writes:
        scale = decimal_scale(v.annotation)
        values, valid = from_series(out[v.name] if scale is None else decimal_mantissa(out[v.name], scale))
        state.write(v, values, scope.rows, valid)
        # A nested column a frame step writes keeps its Series, so a later `Columnar[Item]` read can
        # use its Arrow buffers instead of rebuilding the flat arrays from Python objects.
        state._sources[v.id] = (values, out[v.name])
    if node.outputs is None:
        # Unknown lineage: its frame is all that later nodes see.
        scope.base, scope.names = out, {}
    else:
        scope.names.update((v.name, v) for v in call.writes)
    _emit_rows(Kind.FRAME, node.origin, scope, scope.count(state.n), step=call.id + 1)
