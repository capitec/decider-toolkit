from __future__ import annotations

import dis
import inspect
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from functools import lru_cache
import numbers
import re
import types
import typing
from typing import Any, Callable, Literal

import numpy as np
from decikit.exceptions import IRError
from decikit.pipeline._engine.types import annotation_cache, columnar_item, decimal_scale, is_decimal, is_raw, plain_annotation, raw_base, text_as_str, to_raw_input

OnInvalid = Literal["error", "warn", "default"]
_FILL_TYPES = {int: numbers.Integral, float: numbers.Real, str: str, bool: bool}


class NullPolicy(Enum):
    """What a step's input does when the data holds a null.

    - `REQUIRED` (`x: float`): a null is an error.
    - `MISSING_AS` (`x: float = missing_as(0.0)`): a null is replaced by the fill.
    - `OPTIONAL` (`x: float | None`): the step receives `None`.
    """

    REQUIRED = "required"
    MISSING_AS = "missing_as"
    OPTIONAL = "optional"


class FeatureKind(IntEnum):
    """The typed row array a value of a given annotation is gathered into.

    The integer values are data: compiled trees store them per node and switch
    on them, so they never change.
    """

    F64 = 0
    I64 = 1
    BOOL = 2
    CODE = 3  # str: an int32 dictionary code
    STR = 4  # bytes: a raw string span (address, byte length; -1 for null)


# The array dtype of each kind; a STR value is two of them, (address, byte length).
KIND_DTYPES: dict[FeatureKind, np.dtype] = {
    FeatureKind.F64: np.dtype(np.float64), FeatureKind.I64: np.dtype(np.int64),
    FeatureKind.BOOL: np.dtype(np.bool_), FeatureKind.CODE: np.dtype(np.int32),
    FeatureKind.STR: np.dtype(np.int64),
}

# Annotations whose values live in typed arrays; anything else is a Python object.
TYPED = (float, int, bool)


def is_typed(annotation: Any) -> bool:
    """Whether values of `annotation` live in a typed array: float, int, bool, or a Decimal (an int64).

    >>> is_typed(float), is_typed(str)
    (True, False)
    """
    return annotation in TYPED or is_decimal(annotation)

_KIND_BY_ANNOTATION = {float: FeatureKind.F64, int: FeatureKind.I64, bool: FeatureKind.BOOL,
                       str: FeatureKind.CODE, bytes: FeatureKind.STR}


def feature_kind(annotation: Any) -> FeatureKind:
    """The `FeatureKind` for an annotation; anything unrecognised is `F64`.

    >>> feature_kind(int)
    <FeatureKind.I64: 1>
    """
    kind_annotation = raw_base(annotation) if is_raw(annotation) else plain_annotation(annotation)
    kind = _KIND_BY_ANNOTATION.get(kind_annotation)
    if kind is None:
        # A Decimal is its int64 mantissa, `Decimal | None` included.
        kind = FeatureKind.I64 if is_decimal(kind_annotation) else FeatureKind.F64
    return kind


@annotation_cache
def base_annotation(annotation: Any) -> Any:
    """`T` for an optional `T | None`, else the annotation itself; a numpy number is the Python number of its kind.

    >>> base_annotation(int | None), base_annotation(np.int32)
    (<class 'int'>, <class 'int'>)
    """
    if is_raw(annotation):
        return raw_base(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _builtin(plain_annotation(args[0]))
    return _builtin(annotation)


def _builtin(t: Any) -> Any:
    # A kernel stores a number as float64, int64 or bool; a numpy number is stored the same by every engine.
    # A timedelta64 is a numpy integer by class, but a duration.
    if isinstance(t, type) and issubclass(t, np.generic) and not issubclass(t, np.timedelta64):
        return next((b for n, b in ((np.bool_, bool), (np.integer, int), (np.floating, float)) if issubclass(t, n)), t)
    return t


_ACCESS = re.compile(r"(LOAD|STORE|DELETE)_(?:FAST|DEREF)")


def refuse_none_test(fn: Callable, arg: str, where: str) -> None:
    """Raise if `fn` tests its `Text` argument `arg` with `is None`: a null `Text` is an object too, so it never is."""
    code = getattr(inspect.unwrap(getattr(fn, "py_func", fn)), "__code__", None)
    if code is not None and _tests_none(code, arg):
        raise IRError(f"{where} tests '{arg} is None', which is never true: a null Text is not None, though it equals "
                      f"nothing and has no prefix. To find a null, write `{arg}[1] < 0`, or read the column as "
                      "`str | None`, which runs in Python.")


@lru_cache(maxsize=1024)   # `to_ir` checks an unchanged pipeline on every `pipeline.run()`
def _tests_none(code: types.CodeType, arg: str) -> bool:
    # Whether a function can reach `arg is None` before it gives `arg` another value. It follows the bytecode, since
    # a function made in a notebook or by `exec` may have no source.
    # ponytail: a test through another name, a nested function or an undeclared helper is not seen.
    ins = list(dis.get_instructions(code))
    at = {i.offset: k for k, i in enumerate(ins)}
    todo, seen = [0], set()
    while todo:
        k = todo.pop()
        if k in seen or k >= len(ins):
            continue
        seen.add(k)
        i = ins[k]
        # One instruction may access two names: LOAD_FAST_LOAD_FAST ('x', 'y').
        names = i.argval if isinstance(i.argval, tuple) else (i.argval,)
        uses = [use for use, name in zip(_ACCESS.findall(i.opname), names) if name == arg]
        if "STORE" in uses or "DELETE" in uses:
            continue
        if uses and names[-1] == arg:
            then = [j for j in ins[k + 1:k + 6] if j.opname not in ("COPY", "EXTENDED_ARG")]
            if then[0].opname.endswith("_NONE"):   # POP_JUMP_IF_NONE, POP_JUMP_IF_NOT_NONE
                return True
            if then[0].opname == "LOAD_CONST" and then[0].argval is None and then[1].opname == "IS_OP":
                return True
        if i.opcode in dis.hasjrel:
            todo.append(at[i.argval])
        if not i.opname.startswith(("JUMP", "RETURN", "RAISE", "RERAISE")):
            todo.append(k + 1)
    return False


def nullable(annotation: Any) -> bool:
    """Whether a value declared `annotation` may be `None` (`T | None`).

    >>> nullable(float | None), nullable(float)
    (True, False)
    """
    annotation = plain_annotation(annotation)
    return typing.get_origin(annotation) in (typing.Union, types.UnionType) and type(None) in typing.get_args(annotation)


@dataclass(frozen=True, slots=True)
class Input:
    """One declared input of a step. `fill` is set only for `MISSING_AS`.

    `name` is the column it reads, which a relabel may change; `arg` is the
    function argument it feeds, which never changes (default: `name`).

    Examples
    --------
    ```python
    Input("monthly_net_salary", float, arg="net_income")
    ```
    """

    name: str
    annotation: Any
    null_policy: NullPolicy = NullPolicy.REQUIRED
    fill: Any = None
    arg: str | None = None

    def __post_init__(self) -> None:
        if self.arg is None:
            object.__setattr__(self, "arg", self.name)
        if self.null_policy is NullPolicy.MISSING_AS:
            want = _FILL_TYPES.get(base := base_annotation(self.annotation))
            if want is not None and (not isinstance(self.fill, want) or isinstance(self.fill, bool) and base is not bool):
                raise IRError(f"input '{self.arg}': missing_as({self.fill!r}) does not fit its type "
                              f"{base.__name__}; the fill must be of type {base.__name__}.")


def stored_fill(decl: Input) -> Any:
    """`decl.fill` as it is stored: the int64 of a Decimal fill, else the fill itself.

    >>> stored_fill(Input("x", int, NullPolicy.MISSING_AS, 7))
    7
    """
    scale = decimal_scale(decl.annotation)
    return decl.fill if scale is None or decl.fill is None else to_raw_input(decl.fill, scale)


def read_key(v: Any, decl: Input | None) -> int | tuple[int, str]:
    """Where a reader's array sits in a run's values: a `missing_as` reader has its own fill applied, and a reader of
    another number type than the value's (an `int` read as `float`) its own cast, so each is its own array."""
    if decl is None or columnar_item(decl.annotation) is not None:
        return v.id
    want = base_annotation(decl.annotation)
    cast = f" as {want.__name__}" if want in TYPED and want is not base_annotation(v.annotation) else ""
    if decl.null_policy is not NullPolicy.MISSING_AS:
        return (v.id, cast) if cast else v.id
    return v.id, repr(decl.fill) + cast


@dataclass(frozen=True, slots=True)
class Output:
    """One declared output of a step."""

    name: str
    annotation: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "annotation", text_as_str(self.annotation))


@dataclass(frozen=True, slots=True)
class ParamDecl:
    """One tunable param of a node.

    Parameters
    ----------
    default : Any
        the plain default value; ignored when `required`.
    field_info : Any
        the pydantic `FieldInfo` carrying bounds and descriptions.
        `None` means no constraints.
    shared_key : str | None
        the key under the document's top-level `"shared"` entry, or
        `None` for a param local to its node.
    on_invalid : OnInvalid
        what an invalid value does: `"error"` fails, `"warn"` and
        `"default"` fall back to the default (with and without a warning).
    schema : tuple[tuple[str, str], ...] | None
        for a table-valued param, its `(column, dtype)` pairs
        (`(("product", "str"), ("rate", "float"))`); `None` otherwise.
    arg : str | None
        the function argument a scalar call passes it as (default:
        `name`), for a config param whose document key differs from it.
    seeded_from : str | None
        for a table, the config document its default rows were read from.
    allow_override : bool
        a params document may set this table although `seeded_from` names a document.

    Examples
    --------
    ```python
    ParamDecl("base_rate", float, 5.0, shared_key="base_rate", on_invalid="warn")
    ParamDecl("hi_thresh", float, 0.7, arg="threshold")   # {"hi_thresh": ...} feeds `threshold`
    ```
    """

    name: str
    annotation: Any
    # Defaults and FieldInfo may be unhashable (lists, dicts), so they stay out of hash and ==.
    default: Any = field(default=None, compare=False, hash=False)
    field_info: Any = field(default=None, compare=False, hash=False)
    required: bool = False
    shared_key: str | None = None
    on_invalid: OnInvalid = "error"
    schema: tuple[tuple[str, str], ...] | None = None
    arg: str | None = None
    seeded_from: str | None = None
    allow_override: bool = False

    def __post_init__(self) -> None:
        if self.arg is None:
            object.__setattr__(self, "arg", self.name)
        object.__setattr__(self, "annotation", text_as_str(self.annotation))
