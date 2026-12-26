from __future__ import annotations

import copy
import datetime as dt
import typing
from functools import lru_cache
from typing import Any, Hashable

import numpy as np
import polars as pl
import typing_extensions

from decikit.pipeline._engine.boundary.convert import Rule, from_series, in_rows, rule_for, store_override, store_series
from decikit.pipeline._engine.compile.declared import is_untyped_container, may_hold, schema_of
from decikit.pipeline._engine.compile.outputs import Coded, coded_values
from decikit.pipeline._engine.ir.decls import Input, NullPolicy, base_annotation, is_typed
from decikit.pipeline._engine.run.loose import amounts, loosen
from decikit.pipeline._engine.run.zones import has_datetime_dtype, row_steps_only, zoned_series
from decikit.pipeline._engine.wiring.plan import Call, NodeVersion, Plan
from decikit.types.decimal import Decimal
from decikit.types.nested import struct_item
from decikit.pipeline._engine.types import annotation_cache, columnar_item, decimal_info, item_schema


class State:
    """Every value of one run: a numpy array per `NodeVersion.id`, a validity mask for nullable ones.

    Parameters
    ----------
    values : dict[int, np.ndarray | Coded]
        `NodeVersion.id` -> array of `n` values, or a `Coded` `Literal`
        output, decoded when read.
    valid : dict[int, np.ndarray]
        `NodeVersion.id` -> bool mask of `n` rows; absent means every row is valid.
    frame : pl.DataFrame
        the input frame, which unread columns pass through from.

    Examples
    --------
    ```python
    state = executable.prepare(df)[0]
    state.column("term_cap@term/cap_by_income")   # a polars Series
    state.versions("term_cap@*")                  # every version, in production order
    ```
    """

    def __init__(self, plan: Plan, frame: pl.DataFrame, n: int | None = None):
        self.plan = plan
        self.frame = frame
        self.n = frame.height if n is None else n
        self.values: dict[int, np.ndarray | Coded] = {}
        self.valid: dict[int, np.ndarray] = {}
        self.chains: dict[str, list[NodeVersion]] = {k: list(v) for k, v in plan.chains.items()}
        self._extra = 0
        self._sources: dict[int, tuple[np.ndarray, pl.Series]] = {}
        # Per version id: the compiled representations built from its values, each with the
        # buffers it borrows. Dropped whenever those values are written again.
        self._representations: dict[int, dict[Hashable, tuple[np.ndarray, list]]] = {}

    @classmethod
    def from_frame(cls, plan: Plan, frame: pl.DataFrame, n: int | None = None) -> State:
        """A state holding the plan's input columns read from `frame`; absent columns are all null."""
        from decikit.pipeline._engine.boundary.extract import extract_frame

        state = cls(plan, frame, n)
        names = frame.columns
        rules = input_rules(plan)
        typed = [i for i in _typed(plan) if i.name in names]
        extracted = extract_frame(frame, typed).columns if typed else {}
        for v in plan.versions:
            if v.producer is not None:
                continue
            col = extracted.get(v.name)
            if col is not None:
                state.write(v, col.values, valid=col.validity)
            elif v.name in names:
                # ponytail: a string column becomes Python objects even when only kernels read it
                # (as spans, from `source`); convert on first Python read if big string batches matter.
                column = frame.get_column(v.name)
                values, valid = store_series(column, rules[v.id], in_rows(f"input '{v.name}'", frame.height))
                state.write(v, values, valid=valid)
                state._sources[v.id] = (values, column)
        return state

    def write(self, version: NodeVersion, values: np.ndarray, rows: np.ndarray | None = None,
              valid: np.ndarray | None = None) -> None:
        """Store `values` for `version` on `rows`; `valid` marks which of them are non-null.

        With `rows=None` the array is stored as is (not copied). Rows a write
        never touches stay null.
        """
        vid = version.id
        self._representations.pop(vid, None)   # built from the values this write replaces
        if rows is None:
            self.values[vid] = values
            if valid is not None and not all_set(valid):
                self.valid[vid] = valid
            else:
                self.valid.pop(vid, None)
            return
        if isinstance(values, Coded):
            values = values.decode()
        target = self.values.get(vid)
        if isinstance(target, Coded):
            target = self.values[vid] = target.decode()
        if target is None:
            target = self.values[vid] = np.full(self.n, None, object) if values.dtype == object else np.zeros(self.n, values.dtype)
            self.valid[vid] = np.zeros(self.n, bool)
        elif values.dtype == object and target.dtype != object:
            if valid is not None and not valid.any():
                # Only nulls (an arm that left the name unwritten): keep the typed storage.
                values = target[rows]
            else:
                target = self.values[vid] = _objects(target)
        elif values.dtype != object and target.dtype == object and values.dtype.names is not None:
            if (mask := self.valid.get(vid)) is not None and not mask.any():
                # A struct carry seeded null (object) is later written as a record; rows still null stay zero records.
                target = self.values[vid] = np.zeros(self.n, values.dtype)
            else:
                # Records beside a Python step's dicts (another arm, a loop's seed): all dicts, losing neither.
                values = _objects(values)
        target[rows] = values
        mask = self.valid.get(vid)
        if mask is None:
            if valid is None or all_set(valid):
                return
            mask = self.valid[vid] = np.ones(self.n, bool)
        mask[rows] = True if valid is None else valid

    def read(self, version: NodeVersion, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """`version`'s values and validity mask (`None` = all valid) on `rows`; never written means all null."""
        values, valid = self.values.get(version.id), self.valid.get(version.id)
        if values is None:
            dtype = rule_for(version.annotation).dtype
            values = np.full(self.n, None, object) if dtype == object else np.zeros(self.n, dtype)
            valid = np.zeros(self.n, bool)
        elif isinstance(values, Coded):
            values = values.decode()
        if rows is None:
            return values, valid
        return values[rows], None if valid is None else valid[rows]

    def source(self, version: NodeVersion) -> pl.Series | None:
        """The input frame column `version` was read from, while its values are still that column's.

        Lets a compiled step read an object column's Arrow buffers in place.

        Examples
        --------
        ```python
        state.source(state.versions("channel")[0])   # the frame's "channel" Series
        ```
        """
        values, series = self._sources.get(version.id, (None, None))
        return series if values is not None and self.values.get(version.id) is values else None

    def representation(self, version: NodeVersion, kind: Hashable, build) -> np.ndarray:
        """Return cached compiled representation for `version` and `kind`.

        `build(values, source, alive)` receives full-column values and may append
        backing buffers to `alive` when its representation borrows memory.
        """
        cached = self._representations.setdefault(version.id, {})
        entry = cached.get(kind)
        if entry is None:
            alive: list = []
            values = self.read(version)[0]
            entry = cached[kind] = (build(values, self.source(version), alive), alive)
        return entry[0]

    def record(self, name: str, producer: str, values: np.ndarray, valid: np.ndarray | None = None,
               annotation: Any = None) -> NodeVersion:
        """Store `values` as a new version of `name`, of type `annotation`, appended to its chain; for overrides.

        Examples
        --------
        ```python
        state.record("disposable_income", "override@term/cap_by_income", np.full(state.n, 1200.0),
                     annotation=float)
        ```
        """
        self._extra += 1
        v = NodeVersion(len(self.plan.versions) + self._extra - 1, name, producer, annotation)
        self.chains.setdefault(name, []).append(v)
        self.write(v, values, valid=valid)
        return v

    def override(self, name: str, versions: list[NodeVersion], value: Any) -> tuple[np.ndarray, np.ndarray | None]:
        """Write `value`, one for every row or a list of one per row, over each of `versions` of `name`.

        The declared type of the last takes it as it takes a record's; `ValueError` when it does not.
        """
        rule = input_rules(self.plan).get(versions[-1].id) or rule_for(versions[-1].annotation)
        values, valid = store_override(name, value, rule, self.n)
        for v in versions:
            self.write(v, values.copy(), valid=None if valid is None else valid.copy())
        return values, valid

    def restore(self, old: State, keep: set[int]) -> None:
        """Take back from `old` the values of the versions in `keep`, every override it recorded, and its chains.

        For re-running part of a run: a fresh state replays up to a node, then
        restores what the earlier run had upstream of it.

        Examples
        --------
        ```python
        fresh.restore(state, {v.id for v in plan.versions if v.producer is None})
        ```
        """
        for vid, values in old.values.items():
            if vid in keep or vid >= len(self.plan.versions):
                self.values[vid] = values
                if vid in old.valid:
                    self.valid[vid] = old.valid[vid]
                else:
                    self.valid.pop(vid, None)
        self.chains, self._extra = old.chains, old._extra
        self._representations = {}   # values this rewinds past may have built them

    def versions(self, spec: str) -> list[NodeVersion]:
        """The versions `spec` names: `name` (the latest), `name@path` (by producer) or `name@*` (all).

        Examples
        --------
        ```python
        [v.producer for v in state.versions("term_cap@*")]
        ```
        """
        name, at, producer = spec.partition("@")
        chain = self.chains.get(name, [])
        if producer == "*":
            return list(chain)
        if at:
            return [v for v in chain if v.producer == producer][-1:]
        if chain:
            return chain[-1:]
        return [v for v in self.plan.versions if v.producer is None and v.name == name]

    def column(self, spec: str, version: NodeVersion | None = None) -> pl.Series:
        """One version as a polars Series named `spec`, null where invalid."""
        (v,) = [version] if version is not None else self.versions(spec)
        source = self.source(v)
        if source is not None:
            return source if source.name == spec else source.alias(spec)
        values = self.values.get(v.id)
        if isinstance(values, Coded):
            return values.series(spec)
        return series(spec, *self.read(v), v.annotation, row_steps_only(self.plan))

    def frame_of(self, base: pl.DataFrame, names: dict[str, NodeVersion], rows: np.ndarray | None) -> pl.DataFrame:
        """`base` with the current value of every name in `names` on `rows`, for a frame step."""
        cols = []
        for name, v in names.items():
            source = self.source(v)
            if source is not None:
                cols.append(source if rows is None else source.gather(rows))
            else:
                cols.append(series(name, *self.read(v, rows), v.annotation))
        return base.with_columns(cols) if cols else base


def level_inputs(plan: Plan) -> set[int]:
    """The versions a scorecard's text levels read, by id: they also match a bool (as "true"), a NaN and a special code."""
    return {v.id for c in plan.calls for i, v in zip(c.node.inputs, c.reads) if _is_level(c, i)}


def _is_level(call: Call, decl: Input) -> bool:
    # Trees and tables are row nodes too, but read text as `bytes`.
    return call.node.kind == "row" and _is_str(decl)


def _is_str(decl: Input) -> bool:
    return rule_for(decl.annotation).takes == (str,)


# Both keyed by the plan's identity; a fill value may not be hashable.
@lru_cache(maxsize=64)
def input_rules(plan: Plan) -> dict[int, Rule]:
    """The rule of each value a caller hands in, by version id: an input column, a field of an `each` item."""
    # One that only scorecards read is taken as it comes, and one that a `str` and a `bytes` step read is text.
    reads = [(c, i, v.id) for c in plan.calls for i, v in zip(c.node.inputs, c.reads)]
    free = level_inputs(plan) - {vid for c, i, vid in reads if not _is_level(c, i)}
    text = {vid for _, i, vid in reads if _is_str(i)}
    return {v.id: rule_for(None if v.id in free else str if v.id in text else v.annotation) for v in plan.versions}


@lru_cache(maxsize=64)
def _typed(plan: Plan) -> tuple[Input, ...]:
    return tuple(t for i in plan.inputs if (t := typed_input(i.name, i.annotation)) is not None)


def typed_input(name: str, annotation: Any) -> Input | None:
    """How the boundary reads a column into a typed array, its nulls a mask; `None` for a type kept as Python objects."""
    # Without its `| None`: the boundary knows `int`, and reads an `int | None` as a float. A Decimal keeps its scale.
    if not is_typed(base := base_annotation(annotation)):
        return None
    return Input(name, annotation if decimal_info(annotation) else base, NullPolicy.OPTIONAL)


def series(name: str, values: np.ndarray, valid: np.ndarray | None, annotation: Any = None,
            keep_zones: bool = False) -> pl.Series:
    if values.dtype == object:
        rows = (values if valid is None else np.where(valid, values, None))
        # A struct output read back into Python is a numpy record or a tuple; polars reads dicts (not
        # tuples) for a Struct with nulls, so spell it as the dict a step returns.
        values = rows.tolist()
        if struct_item(base_annotation(annotation)) is not None:
            values = [record_value(x, annotation) for x in values]
        if not may_hold(annotation, kind=dt.datetime):
            return _from_values(name, values, annotation)
        # Built first, and walked for zones only when what polars made can hide one, or it refused to build without
        # widening: widened, an aware time becomes UTC text or a number.
        try:
            built = _from_values(name, values, annotation, widen=False)
        except (pl.exceptions.PolarsError, TypeError):
            built = None
        if built is None or built.dtype == pl.Object or has_datetime_dtype(built.dtype):
            if (kept := zoned_series(name, values, keep_zones)) is not None:
                return kept
        return built if built is not None else _from_values(name, values, annotation)
    if values.dtype.names is not None:
        # A struct output is a record per row; polars reads dicts (not tuples) for a Struct
        # with nulls, so spell each row as the dict a step returns.
        names = values.dtype.names
        rows = [None if valid is not None and not valid[i] else dict(zip(names, row))
                for i, row in enumerate(values.tolist())]
        dtype = declared_dtype(annotation)
        return pl.Series(name, rows, dtype=dtype if isinstance(dtype, pl.Struct) else None)
    s = pl.Series(name, values)
    if valid is not None:
        s = s.scatter(np.flatnonzero(~valid), None)
    if (info := decimal_info(annotation)) is not None:
        # The int64 mantissa as a Decimal(38, scale): cast scales it up, the division brings it back.
        s = s.cast(pl.Decimal(38, info.scale)) / 10 ** info.scale
    return s


def _from_values(name: str, values: list, annotation: Any, widen: bool = True) -> pl.Series:
    # Polars infers a list's element type from its first row: `[[1, 2], [1.5]]` would become ints,
    # and an all-null `Literal` column `Null`.
    if is_untyped_container(annotation):
        return pl.Series(name, loosen(name, values), strict=False)
    if may_hold(annotation, kind=Decimal):
        values = [amounts(x) for x in values]
    dtype = declared_dtype(annotation)
    keep = isinstance(dtype, (pl.List, pl.Struct, pl.Array)) or coded_values(base_annotation(annotation))
    if keep:
        return pl.Series(name, values, dtype=dtype)
    if schema_of(annotation) is not None:
        # The step's values were checked against the declaration, so what polars widens (an int
        # beside a float) is the same number; its strict inference would truncate a later float.
        # A part with no polars type (a date, a `dict[str, float]`) is left to polars to infer.
        dtype = annotated_dtype(annotation, lambda t: declared_dtype(t) if decimal_info(t) else _POLARS_FIELD.get(base_annotation(t)))
        return pl.Series(name, values, dtype=dtype, strict=False)
    try:
        s = pl.Series(name, values)
    except TypeError:
        if not widen:
            raise
        s = pl.Series(name, values, strict=False)
    # Only nulls (or no rows) infer `Null`: the declared type keeps the schema the pipeline's, not the data's.
    return s.cast(dtype) if dtype is not None and s.dtype == pl.Null else s


def _objects(values: np.ndarray) -> np.ndarray:
    # `astype(object)` makes a record a tuple, which no reader takes for a struct; spell it as the dict a step returns.
    if values.dtype.names is None:
        return values.astype(object)
    return np.fromiter((dict(zip(values.dtype.names, row)) for row in values.tolist()), object, len(values))


def all_set(mask: np.ndarray) -> bool:
    # A third of the cost of `mask.all()`, which a one-record run asks several times per step.
    return np.count_nonzero(mask) == mask.size


def record_value(value: Any, annotation: Any = None) -> Any:
    """A single record row as the dict a step returns, from `values.tolist()[i]`.

    A compiled struct output is a numpy record, which `tolist()` turns into a
    tuple of fields (or leaves as a `np.void` in an object array); a step
    returns a dict, so a record's run must agree. A Decimal value is boxed by the caller.
    """
    item = struct_item(base_annotation(annotation))
    if item is not None and value is not None and not isinstance(value, dict):
        return dict(zip((name for name, _ in item_schema(item)),
                        value.tolist() if isinstance(value, np.void) else value))
    return value


def fill_missing(values: np.ndarray, valid: np.ndarray, fill: Any) -> np.ndarray:
    """`values` with `fill` on every row `valid` marks missing.

    A list, dict or tuple fill is one value per row (a fresh copy each, so a
    step mutating it changes neither the declaration nor other rows);
    `np.where` would broadcast it into zero or several columns.
    """
    if not isinstance(fill, (list, dict, tuple)):
        return np.where(valid, values, fill)
    out = _objects(values)
    for i in np.flatnonzero(~valid):
        out[i] = copy.deepcopy(fill)
    return out


def holds_no_type(dtype: pl.DataType) -> bool:
    # What polars gives a column of only nulls or only empty lists.
    return dtype == pl.Null or isinstance(dtype, (pl.List, pl.Array)) and holds_no_type(dtype.inner)


def declared_dtype(annotation: Any) -> pl.DataType | None:
    """The polars dtype of `annotation` (`list[float]` -> `List(Float64)`), or `None` when polars can't say.

    A `Struct[Item]` is a `Struct` of its fields, a `Columnar[Item]` a
    `List` of it, so an all-empty such column still keeps its declared shape
    rather than inferring `Null`.
    """
    # Outside the cache, whose key drops the metadata a Decimal's scale is in.
    info = decimal_info(annotation)
    return _python_dtype(annotation) if info is None else pl.Decimal(38, info.scale)


@annotation_cache
def _python_dtype(annotation: Any) -> pl.DataType | None:
    if annotation is None:
        return None
    if (values := coded_values(base_annotation(annotation))) is not None:
        return values[1]
    item = struct_item(base_annotation(annotation))
    if item is not None:
        return _item_dtype(item)
    item = columnar_item(annotation)
    if item is not None:
        return pl.List(_item_dtype(item))
    try:
        dtype = pl.DataType.from_python(base_annotation(annotation))
    except (TypeError, ValueError):
        return None
    inner = dtype
    while isinstance(inner, (pl.List, pl.Array)):
        inner = inner.inner
    # A bare `list` has no element type (polars gives the class, or `Null`), and `object` no polars one.
    return None if isinstance(inner, type) or inner in (pl.Null, pl.Object) else dtype


def annotated_dtype(annotation: Any, leaf=declared_dtype, _within: tuple = ()) -> Any:
    # A polars dtype as is, a TypedDict a Struct and a list a List of their parts' dtypes, which `leaf` gives;
    # None when any part has none, as a TypedDict that holds itself does.
    if isinstance(annotation, pl.DataType) or (isinstance(annotation, type) and issubclass(annotation, pl.DataType)):
        return annotation
    t = base_annotation(annotation)
    if typing_extensions.is_typeddict(t):
        if t in _within:
            return None
        fields = {name: annotated_dtype(ft, leaf, (*_within, t)) for name, ft in item_schema(t)}
        return None if None in fields.values() else pl.Struct(fields)
    if typing.get_origin(t) is list and (inner := annotated_dtype(typing.get_args(t)[0], leaf, _within)) is not None:
        return pl.List(inner)
    return leaf(annotation)


_POLARS_FIELD = {float: pl.Float64, int: pl.Int64, bool: pl.Boolean, str: pl.String}


def _item_dtype(item: Any) -> pl.Struct:
    return pl.Struct([pl.Field(name, declared_dtype(t) or pl.Object()) for name, t in item_schema(item)])
