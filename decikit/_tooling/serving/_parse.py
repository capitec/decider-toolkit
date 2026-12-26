import datetime as dt
import enum
import functools
import typing as t

import polars as pl
import typing_extensions as te
from pydantic import ConfigDict, TypeAdapter, ValidationError
from pydantic_core import from_json
from pydantic_core.core_schema import any_schema

from decikit._tooling.serving._errors import InputParsingError
from decikit.types.decimal import amount_adapter
from decikit.types.nested import struct_item
from decikit.pipeline._engine.compile.declared import may_hold
from decikit.pipeline._engine.run.loose import rows_frame
from decikit.pipeline._engine.run.zones import mixes_zones
from decikit.pipeline.ir import base_annotation, without_absent


def parse_application_json(data: bytes) -> t.Union[t.Dict[str, t.Any], pl.DataFrame]:
    # An object is one record for the single-record path; an array of objects is a frame.
    # pydantic_core's parser answers the same values as `json.loads`, about 4x faster.
    value = from_json(data)
    if isinstance(value, dict):
        return value
    if not value:
        raise InputParsingError("request body is an empty array; send at least one record or a single object")
    return rows_frame(value)


def _from_all_rows(scan: t.Callable[..., pl.LazyFrame], data: bytes, text: t.Collection[str] = ()) -> pl.DataFrame:
    # By default polars takes the columns and types from the first 100 rows, and drops a JSONL key first sent later.
    # The columns of `text` are read as text, not inferred.
    first = scan(data).collect_schema()
    every = scan(data, infer_schema_length=None).collect_schema()
    return scan(data, schema={name: pl.String if name in text else _widen(first.get(name, dtype), dtype)
                              for name, dtype in every.items()}).collect()


def _widen(first: pl.DataType, every: pl.DataType) -> pl.DataType:
    # Later rows add fields and widen numbers, but never turn numbers into text or text into numbers: one stray cell
    # would make every `n == 1` false without an error, and a code "0071" after blank rows would become 71.
    if isinstance(first, pl.List) and isinstance(every, pl.List):
        return pl.List(_widen(first.inner, every.inner))
    if isinstance(first, pl.Struct) and isinstance(every, pl.Struct):
        fields = dict(first)
        return pl.Struct({name: _widen(fields.get(name, dtype), dtype) for name, dtype in every})
    return first if first != pl.Null and (first == pl.String) != (every == pl.String) else every


DEFAULT_INPUT_HANDLERS = {
    "application/json": parse_application_json,
    "application/vnd.apache.arrow.stream": pl.read_ipc_stream,
    "application/vnd.apache.arrow.file": pl.read_ipc,
    "application/jsonl": functools.partial(_from_all_rows, pl.scan_ndjson),
    "application/x-parquet": pl.read_parquet,
    "text/csv": functools.partial(_from_all_rows, pl.scan_csv),
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": pl.read_excel,
    "application/vnd.ms-excel": pl.read_excel,
}


def media_type(value: str) -> tuple[str, dict[str, str]]:
    kind, *params = value.split(";")
    pairs = (param.partition("=") for param in params)
    return kind.strip().lower(), {k.strip().lower(): v.strip().strip('"') for k, _, v in pairs}


def has_date(annotation: t.Any) -> bool:
    # A TypedDict stays a dict for the step, so its date fields can be coerced in place; one that holds itself
    # is looked at once.
    seen, todo = set(), [annotation]
    while todo:
        a = todo.pop()
        if isinstance(a, type) and issubclass(a, dt.date):
            return True
        if not te.is_typeddict(a):
            todo += t.get_args(a)
        elif a not in seen:
            seen.add(a)
            todo += te.get_type_hints(a).values()
    return False


def has_nested_datetime(annotation: t.Any) -> bool:
    # A `datetime` below the top level is where one record can hold a naive and an aware time together.
    return base_annotation(annotation) is not dt.datetime and may_hold(annotation, kind=dt.datetime)


def _zone_mix(name: str) -> InputParsingError:
    return InputParsingError(f"input {name!r} mixes timestamps with and without a time zone; send all of one kind")


@functools.cache
def _adapter(annotation: t.Any) -> TypeAdapter:
    # Keeps the keys a TypedDict doesn't declare: one declaring only the date fields must not drop the rest.
    # pydantic takes a config only for a container, hence the one-element list. An amount beside a date stays as sent.
    return amount_adapter(list[annotation], lambda scale: any_schema(), config=ConfigDict(extra="allow"))


def coerce_record(record: t.Dict[str, t.Any], dates: t.Dict[str, t.Any],
                  nested: t.Collection[str] = ()) -> t.Dict[str, t.Any]:
    # JSON has no dates, so ISO strings become the declared date/datetime. Only inputs holding dates are
    # validated: JSON already delivers everything else as the step expects, and validation costs per request.
    # A bare `dict` says nothing about which strings are dates, so its contents are left as sent.
    out = dict(record)
    for name, annotation in dates.items():
        if out.get(name) is not None:
            try:
                out[name] = _adapter(annotation).validate_python([out[name]])[0]
            except ValidationError as e:
                raise InputParsingError(
                    f"input {name!r} is declared {annotation} but got {out[name]!r}{_date_hint(e)} "
                    f"({e.errors()[0]['msg']})") from None
    for name in nested:
        if out.get(name) is not None and mixes_zones(out[name]):
            raise _zone_mix(name)
    return out


def coerce_frame(df: pl.DataFrame, dates: t.Dict[str, t.Any], zones: bool = True) -> pl.DataFrame:
    # Every date column goes through the same validation as a single record, once per column.
    # `zones` keeps each zone-aware value's own offset (a column of Python datetimes); without it they become UTC.
    casts = []
    for name, annotation in dates.items():
        if name not in df.columns:
            continue
        base = base_annotation(annotation)
        column = df.get_column(name)
        if column.dtype == pl.String and base in (dt.date, dt.datetime):
            col = _iso_column(column, annotation, base, zones)
            if col is None:
                col = _coerce_nested(column, annotation, zones)
            casts.append(col.cast(pl.Date if base is dt.date else pl.Datetime) if col.dtype == pl.Null else col)
        elif isinstance(column.dtype, (pl.List, pl.Struct)):
            casts.append(_coerce_nested(column, annotation, zones))
    return df.with_columns(casts) if casts else df


def _date_hint(e: ValidationError) -> str:
    return '; send dates as ISO strings like "2026-01-31".' if "date" in e.errors()[0]["type"] else "."


def _coerce_nested(column: pl.Series, annotation: t.Any, zones: bool = True) -> pl.Series:
    rows = column.to_list()
    present = [i for i, row in enumerate(rows) if row is not None]
    try:
        coerced = _adapter(annotation).validate_python([without_absent(rows[i], annotation) for i in present])
    except ValidationError as e:
        err = e.errors()[0]
        row, *path = err["loc"]
        raise InputParsingError(
            f"input {column.name!r} is declared {annotation} but row {present[row]} "
            f"{'field ' + '.'.join(map(str, path)) + ' ' if path else ''}got {err['input']!r:.80}"
            f"{_date_hint(e)} ({err['msg']})") from None
    for i, value in zip(present, coerced):
        rows[i] = value
    if mixes_zones(rows):
        raise _zone_mix(column.name)
    return typed_column(column.name, rows, zones)


def typed_column(name: str, rows: list, zones: bool = True) -> pl.Series:
    # Not `pl.Series`, which takes the struct's keys and types from the first row alone.
    try:
        typed = rows_frame([{name: row} for row in rows]).get_column(name)
    except (pl.exceptions.PolarsError, TypeError) as e:
        raise InputParsingError(f"{name!r} cannot be held in one column: {e}") from None
    # A polars column holds one zone and turns every offset into it; Python objects keep each value's own offset.
    return pl.Series(name, rows, dtype=pl.Object) if zones and _zoned(typed.dtype) else typed


def _zoned(dtype: pl.DataType) -> bool:
    if isinstance(dtype, pl.Datetime):
        return dtype.time_zone is not None
    if isinstance(dtype, (pl.List, pl.Array)):
        return _zoned(dtype.inner)
    return isinstance(dtype, pl.Struct) and any(_zoned(f.dtype) for f in dtype.fields)


_DAY = r"[1-9][0-9]{3}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
_ISO_DATE = f"^{_DAY}$"
_ISO_STAMP = (f"^({_DAY}T(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\\.[0-9]{{1,6}})?)"
              r"(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?$")


def _iso_column(column: pl.Series, annotation: t.Any, base: t.Any, zones: bool = True) -> t.Optional[pl.Series]:
    # One vectorised parse when every value is plain ISO (`2026-01-31`, `2026-01-31T10:00:00[.ffffff][Z|+02:00]`),
    # the shapes callers send. Anything else returns None for the per-value parse, which decides what
    # a record would decide; the grammar is a subset of what that parse accepts.
    try:
        if base is dt.date:
            return column.str.to_date("%Y-%m-%d") if column.drop_nulls().str.contains(_ISO_DATE).all() else None
        groups = column.str.extract_groups(_ISO_STAMP)
        text, zone = groups.struct.field("1"), groups.struct.field("2")
        if text.null_count() != column.null_count():
            return None
        fraction = "%.f" if text.str.contains(".", literal=True).any() else ""
        zoned = len(zone) - zone.null_count()
        if zoned == 0:
            return text.alias(column.name).str.to_datetime(f"%Y-%m-%dT%H:%M:%S{fraction}")
        if zoned != len(text) - text.null_count():
            raise _zone_mix(column.name)
        if not zones:
            return column.str.to_datetime(f"%Y-%m-%dT%H:%M:%S{fraction}%#z", time_zone="UTC")
        naive = text.alias(column.name).str.to_datetime(f"%Y-%m-%dT%H:%M:%S{fraction}")
        adapter = _adapter(annotation)
        tzinfo = {z: adapter.validate_python([f"2000-01-01T00:00:00{z}"])[0].tzinfo
                  for z in zone.drop_nulls().unique().to_list()}
        values = [v and v.replace(tzinfo=tzinfo.get(z)) for v, z in zip(naive.to_list(), zone.to_list())]
        return pl.Series(column.name, values, dtype=pl.Object)
    except (pl.exceptions.PolarsError, ValidationError):
        return None


_DUMMY = {bool: False, int: 1, str: "", bytes: "", dt.date: dt.date(2000, 1, 1),
          dt.datetime: dt.datetime(2000, 1, 1), dt.time: dt.time(), dt.timedelta: dt.timedelta()}


def dummy(annotation: t.Any, _within: tuple = ()) -> t.Any:
    # 1 rather than 0 so an ordinary ratio doesn't divide by zero; one element so a list has a dtype.
    # A TypedDict inside itself is None, and a list of it empty.
    a = base_annotation(annotation)
    a = struct_item(a) or a   # `Struct[Item]` is Item's dict at this boundary
    if a in _within:
        return None
    origin = t.get_origin(a) or a
    if origin is list:
        item = dummy(t.get_args(a)[0], _within) if t.get_args(a) else 1.0
        return [] if item is None else [item]
    if te.is_typeddict(a):
        return {k: dummy(h, (*_within, a)) for k, h in te.get_type_hints(a).items()}
    if origin is dict:
        return {}
    if origin is t.Literal:
        return next((x for x in t.get_args(a) if x is not None), 1.0)
    if isinstance(origin, type) and issubclass(origin, str):
        return next(iter(origin)).value if issubclass(origin, enum.Enum) else ""
    return _DUMMY.get(origin, 1.0)
