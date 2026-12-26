"""Every value of a plan has one declared type, checked here and nowhere else."""
from __future__ import annotations

import datetime as dt
from itertools import pairwise
from types import UnionType
from typing import Annotated, Any, Iterator, Literal, Sequence, Union, get_args, get_origin

import polars as pl
from typing_extensions import is_typeddict

from decikit.exceptions import WiringError
from decikit.pipeline._engine.ir.decls import Input, base_annotation, nullable
from decikit.pipeline._engine.types import decimal_info, text_as_str, type_name, unalias
from decikit.pipeline._engine.wiring.plan import Branch, Call, Loop, NodeVersion, Resolved, ScatterGather, walk
from decikit.types.nested import Columnar, Struct
from decikit.types.text import Text


def kind(annotation: Any) -> Any:
    """What a value declared `annotation` is, or `None` when that does not say one type.

    A Decimal is `(class, scale)`, a list `(list, kind of its items)` and a record `(dict, its TypedDict)`; `Text`,
    `bytes` and a `Literal` of strings are all `str`. A polars dtype is the Python type of its values.

    >>> kind(float | None), kind(list[int]), kind(Any)
    (<class 'float'>, (<class 'list'>, <class 'int'>), None)
    """
    if type(annotation) is type and annotation in (float, int, bool, str):
        return annotation   # most values of a pipeline
    annotation = unalias(annotation)
    # The list output of a tree or table names its column's polars dtype.
    dtype = getattr(annotation, "dtype", annotation)
    if isinstance(dtype, (pl.DataType, pl.datatypes.DataTypeClass)):
        if isinstance(dtype, (pl.List, pl.Array)):
            return list, kind(dtype.inner)
        # Null, Object and a bare polars Decimal do not say what their values are.
        t = None if dtype in (pl.Null, pl.Object, pl.Decimal) else dtype.to_python()
        return (list, None) if t is list else (dict, dtype) if t is dict else str if t is bytes else t
    # A `Literal` is not looked up: each helper hashes its annotation, slow for a tree's thousands of choices.
    t = annotation if get_origin(annotation) is Literal else base_annotation(annotation)
    origin = get_origin(t) or t
    if origin is Literal:
        kinds = {type(x) for x in get_args(t)}
        return kinds.pop() if len(kinds) == 1 else None
    if origin in (None, Any, object, Union, UnionType):
        return None
    if (info := decimal_info(annotation)) is not None:
        return info.cls, info.scale
    if origin is list:
        return list, kind(get_args(t)[0]) if get_args(t) else None
    if origin in (Columnar, Struct):
        record = dict, get_args(t)[0] if get_args(t) else dict
        return (list, record) if origin is Columnar else record
    if origin is dict or is_typeddict(origin):
        return dict, dict if origin is dict else t
    return str if t is bytes else origin


def fits(have: Any, want: Any) -> bool:
    """Whether a value of kind `have` may be read as `want`: the same kind, an int as a float, a record as another.

    >>> fits(kind(list[int]), kind(list[float])), fits(kind(float), kind(int))
    (True, False)
    """
    if have == want or (have, want) == (int, float):
        return True
    if type(have) is type(want) is tuple and have[0] is want[0] in (list, dict):
        return have[0] is dict or None in (have[1], want[1]) or fits(have[1], want[1])
    return False


def check_types(root: Resolved, versions: Sequence[NodeVersion]) -> tuple[Input, ...]:
    """Give each value no step writes its readers' type, and refuse a plan holding an untyped or mistyped one.

    `versions` is every version of the plan. Returns the input columns, each as its first typed reader declares it.
    The `WiringError` lists every problem of the plan, not only the first.
    """
    nodes = [(r, r.node.origin.path) for r in walk(root)]
    reads: list[tuple[str, Input, NodeVersion]] = []
    documents = {path for r, path in nodes if isinstance(r, Call) and r.node.kind == "row"}
    for r, path in nodes:
        if isinstance(r, Call):
            reads += [(path, i, v) for i, v in zip(r.node.inputs, r.reads)]
        elif isinstance(r, ScatterGather):
            reads.append((path, Input(r.node.column, list[dict]), r.column))
    first: dict[int, tuple[str, Input]] = {}
    for path, i, v in reads:
        if v.annotation is None and kind(i.annotation) is not None:
            v.annotation, first[v.id] = i.annotation, (path, i)
    joined = [p for r, path in nodes for p in _joined(r, path)]
    problems = [p for r, path in nodes if isinstance(r, Call) for p in _untyped(r, path)] + joined
    problems += [p for path, i, v in reads for p in _misread(path, i, v, first.get(v.id), path in documents)]
    if problems:
        lines = list(dict.fromkeys(problems))
        raise WiringError(lines[0] if len(lines) == 1 else
                          f"{len(lines)} type problems in this pipeline:" + "".join(f"\n  {p}" for p in lines))
    # Only an input column nothing reads has no type. A runner would hand on anything else as it is stored.
    untyped = [(v.name, v.producer) for v in versions if v.annotation is None and v.producer is not None]
    assert not untyped, f"wiring left values without a type: {untyped}"
    columns = [v for v in versions if v.producer is None]
    return tuple(first[v.id][1] if v.id in first else Input(v.name, v.annotation) for v in columns)


def _untyped(call: Call, path: str) -> Iterator[str]:
    """What the step of `call` leaves without a type."""
    node = call.node
    frame = node.kind == "frame"
    args = [d for d in (*(() if frame else node.inputs), *node.params)
            if getattr(d, "schema", None) is None and kind(d.annotation) is None]
    outputs = [o for o in node.outputs if kind(o.annotation) is None]
    if (args or outputs) and not frame and getattr(node.fn, "__name__", "") == "<lambda>":
        yield f"{path}: a lambda declares no types; write it as a function, `def name(x: float) -> float: ...`"
        return
    versions = {i.arg: v for i, v in zip(node.inputs, call.reads)}
    for d in args:
        v = versions.get(d.arg)
        fix = f"write its type, for example `{d.arg}: {_example(d.annotation)}`" \
            if v is None or not v.producer or kind(v.annotation) is None else f"write `{d.arg}: {_shown(v.annotation)}`, as {v.producer} writes it"
        yield f"{path}: argument {d.arg!r} {_said(d.annotation)}; {fix}"
    for o in outputs:
        like = _example(o.annotation)
        fix = f"writes={{{o.name!r}: {like}}}" if frame else f"-> {like}"
        yield f"{path}: output {o.name!r} {_said(o.annotation)}; write its type, for example `{fix}`"
    for v in versions.values() if frame else ():
        if v.annotation is None:
            yield (f"{path}: no step says what type the {_place(v)} {v.name!r} has; write its type, for example "
                   f"`reads={{{v.name!r}: str}}`")


# The polars dtypes that hold the values of a Python type and nothing else: no other width, unit or time zone.
_PYTHON = {pl.String: str, pl.Binary: bytes, pl.Boolean: bool, pl.Int64: int, pl.Float64: float, pl.Date: dt.date,
           pl.Time: dt.time, pl.Datetime("us"): dt.datetime, pl.Duration("us"): dt.timedelta}


def _joined_type(annotation: Any) -> Any:
    """The type `annotation` names. A branch or loop joins two values only when this is equal for both.

    One column holds a joined value, and polars changes or drops the values that are of another type. So these are all
    the spellings that count as one type, for items too: an alias, `T | None` and `Annotated[T, ...]` are `T`, a numpy
    number is the Python one, a `Literal` is the type of its choices, `Struct[R]` is `R`, `Columnar[R]` is `list[R]`,
    a polars dtype is its type in `_PYTHON`, and a Decimal is its class and scale.
    """
    t = unalias(annotation)
    origin, args = get_origin(t), get_args(t)
    if origin in (Union, UnionType):
        some = [a for a in args if a is not type(None)]
        return _joined_type(some[0]) if len(some) == 1 else t
    if origin is Literal:
        kinds = {type(x) for x in args}
        return kinds.pop() if len(kinds) == 1 else t
    if (info := decimal_info(t)) is not None:
        return info.cls, info.scale
    if origin is Annotated or origin is Struct:
        return _joined_type(args[0])
    dtype = getattr(t, "dtype", t)   # the list output of a tree or table names its column's
    if isinstance(dtype, pl.List):
        return list, _joined_type(dtype.inner)
    if isinstance(dtype, (pl.DataType, pl.datatypes.DataTypeClass)):
        # Polars calls a dtype equal to its bare class, which leaves out the fields or the time zone.
        return _PYTHON.get(dtype, (type(dtype), dtype))
    if args:
        return (list if origin is Columnar else origin, *map(_joined_type, args))
    return t if t is Text else base_annotation(origin or t)


def _joined(r: Resolved, path: str) -> Iterator[str]:
    """The names whose value a branch or loop takes from versions of different types."""
    if isinstance(r, Branch):
        what, joins = f"branch {path}: the arms", [(m.version.name, (*m.arms, m.prior)) for m in r.merges]
    elif isinstance(r, Loop):
        what = f"loop {path}: the starting value and the body"
        joins = [(c.version.name, (c.initial, c.last)) for c in r.carries]
    else:
        return
    for name, versions in joins:
        # The null of an arm that does not emit the name is written by the branch itself.
        versions = [v for v in versions if v is not None and v.producer != path]
        said = {v.producer: v.annotation for v in versions if v.annotation is not None}
        for v in versions:
            if v.annotation is None:
                v.annotation = next(iter(said.values()), None)
        # Not `fits`: one column holds them all, so the fields only one of two records has would be lost.
        types = {p: _joined_type(text_as_str(a)) for p, a in said.items() if kind(a) is not None}
        if any(t != u for t, u in pairwise(types.values())):
            yield f"{what} disagree on the type of {name!r}: " + ", ".join(
                f"{p or 'the input column'} writes {_shown(a) if types.get(p) is str else type_name(a)}"
                for p, a in said.items())


def _misread(path: str, decl: Input, v: NodeVersion, first: tuple[str, Input] | None, document: bool) -> Iterator[str]:
    """Why the step at `path` cannot read `v` as `decl`; `first` is the first typed reader of one no step wrote.

    A `document` is a tree, table or scorecard. It only does arithmetic on a number, so it may read a bool as 0 or 1.
    """
    if v.annotation is decl.annotation:
        return
    have, want = kind(v.annotation), kind(decl.annotation)
    if have is None or want is None:
        return
    if first is not None:
        if _column(v.annotation) != _column(decl.annotation):
            yield (f"{first[0]} reads {_place(v)} {v.name!r} as {_shown(v.annotation)}, but {path} reads it as "
                   f"{_shown(decl.annotation)}; an {_place(v)} has one type. Annotate both the same, and convert in "
                   "the step that needs the other type.")
    elif not fits(have, want) and not (document and have is bool and want in (int, float)):
        want = _shown(decl.annotation)
        fix = (f"Declare `{want.removesuffix(' | None')}` in {v.producer}, or add a step before {path} that converts it."
               if document else "Annotate both the same, and convert in the step that needs the other.")
        yield f"{path} reads {v.name!r} as {want}, but {v.producer} writes it as {_shown(v.annotation)}. {fix}"


def _place(v: NodeVersion) -> str:
    return "input column" if v.producer is None else "item field"


def _column(annotation: Any) -> Any:
    # A column is read once for all its readers, so a nested one has the same fields for each of them.
    k = kind(annotation)
    return base_annotation(annotation) if isinstance(k, tuple) and k[0] in (list, dict) else k


def _shown(annotation: Any) -> str:
    # Text is a `str` to its reader, whatever way it was declared: a tree reads `bytes` and writes a `Literal` of
    # what may be thousands of choices.
    if kind(annotation) is str:
        return "str | None" if nullable(annotation) else "str"
    return type_name(annotation)


def _example(annotation: Any) -> str:
    """What to write in place of `annotation`, which does not say one type."""
    if isinstance(annotation, pl.Decimal):
        return f"Decimal[18, {annotation.scale}]"
    if get_origin(annotation) is Literal and None in get_args(annotation):
        choices = Literal[tuple(x for x in get_args(annotation) if x is not None)]
        if kind(choices) is not None:
            return type_name(choices | None)
    return "float"


def _said(annotation: Any) -> str:
    if base_annotation(annotation) in (None, Any):
        return "has no type"
    return f"is declared {type_name(annotation)}, which is not one type"
