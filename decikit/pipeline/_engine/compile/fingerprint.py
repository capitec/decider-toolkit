from __future__ import annotations

import dataclasses
import datetime
import dis
import enum
import fractions
import functools
import hashlib
import importlib.metadata
import os
import re
import sys
import sysconfig
import types
from decimal import Decimal
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from llvmlite import ir
from numba import types as numba_types
from numba.core.dispatcher import Dispatcher
from numba.extending import _Intrinsic

from decikit._utils.function_dispatch import Dispatcher as Overloaded
from decikit.pipeline._engine.params.declare import InputRef, MissingAs, ParamSpec
from decikit.pipeline.registry import import_path

_OWN_CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))) + os.sep
_LIBRARY_ROOTS = tuple({os.path.join(p, "") for p in map(sysconfig.get_paths().get, ("stdlib", "purelib", "platlib"))})


class NoContentKey(ValueError):
    """A function reads something outside the list of kinds `fingerprint` keys by value."""


class _Walk:
    """The state of one traversal: the hash being fed, what was visited, and what it met that has no content key.

    `seen` numbers each function, class and module in the order met; `open` holds the containers being walked.
    `where` is the (name, site) of the closure variable or global being read; `found` is what `hidden_state`
    reports, None while what is walked is not the step author's to fix.
    """

    __slots__ = ("h", "seen", "open", "found", "where", "unkeyed")

    def __init__(self, found: list | None = None):
        self.h = hashlib.sha256()
        self.seen: dict = {}
        self.open: set = set()
        self.found = found
        self.where: tuple[str, str] = ("", "")
        self.unkeyed: tuple[Any, str, str] | None = None

    def part(self, found: list | None, where: tuple[str, str]) -> _Walk:
        # A walk of one part, hashed apart.
        w = _Walk(found)
        w.seen, w.open, w.where = dict(self.seen), set(self.open), where
        return w

    def repeated(self, key: Any) -> bool:
        # Hashes which one it was: `(f, g, f)` and `(f, g, g)` both end in a function already met.
        if key in self.seen:
            self.h.update(f"<seen {self.seen[key]}>".encode())
            return True
        self.seen[key] = len(self.seen)
        return False


def fingerprint(fn: Callable) -> str:
    """A content hash of a function: what its compiled code depends on, and nothing else.

    Covers the bytecode with its constants, the argument layout, closure cell
    values and the globals it reads: functions by their own content (an
    `lru_cache` wrapper by the function it wraps; one of the standard library or
    an installed package by its name, version, code and closure, not what it
    reaches), modules by name plus what the function reaches through them
    (`mod.LIMIT`), a function of `decikit.analytics` by its overloads, classes
    by `module:qualname` and their own methods and constants, and data by value:
    numbers, strings, dates, Decimals, regexes, enum members, numpy arrays,
    polars DataFrames, and tuples, lists, dicts and sets of those. Leaves out the function's name, file and line numbers, so
    renaming or moving a step keeps its compiled code, while editing a
    constant, a closure value or a global it reads does not.

    Raises `NoContentKey` for a function reading anything else. Its answer could
    change without the key changing, so it is neither compiled nor cached.

    Examples
    --------
    ```python
    def f(x: float) -> float:
        return x * 2.0

    def g(x: float) -> float:
        return x * 2.0

    fingerprint(f) == fingerprint(g)  # True
    ```
    """
    w = _Walk()
    _function(w, fn, root=True)
    if w.unkeyed is not None:
        value, name, site = w.unkeyed
        raise NoContentKey(f"reads {type(value).__name__} `{name}` ({site}), which compiled code cannot follow when it "
                           "changes; read a number, text, tuple or numpy array, or take it as a param()")
    return w.h.hexdigest()


def hidden_state(fn: Callable) -> list[tuple[str, str, str, str]]:
    """The objects `fn` reads that a config document, a diff or a kernel cannot see.

    One `(name, kind, type_name, site)` per closure variable or module global
    that holds an instance of a class of your own, or a `dict`, `list` or
    `set` that can be edited in place, and per such object a class of your
    own holds as a public attribute (named `Holder.registry`). `kind` is `"object"` or `"container"`.
    Modules, functions, classes, enum members, numbers, strings, dates,
    tuples and frozensets of those, arrays and frames are data, not hidden state.

    Examples
    --------
    ```python
    registry = Register()

    def step(x: float) -> float:
        return registry.cap(x)

    hidden_state(step)  # [('registry', 'object', 'Register', 'module global in step.py:3')]
    ```
    """
    w = _Walk([])
    _function(w, fn, root=True)
    return w.found


def cpu_target() -> tuple[str, str, str]:
    """The (LLVM triple, CPU name, CPU features) this process compiles for.

    numba's disk cache misses silently on another CPU; record this at build
    time and compare it on the serving host.

    Examples
    --------
    ```python
    triple, cpu, features = cpu_target()
    ```
    """
    from numba.core.registry import cpu_target as target

    return target.target_context.codegen().magic_tuple()


def _function(w: _Walk, fn: Any, root: bool = False) -> None:
    if isinstance(fn, Dispatcher):
        # The signatures count only when it compiles no others: a lazy one's grow with its calls.
        locked = None if fn._can_compile else sorted(map(str, fn.nopython_signatures))
        w.h.update(repr((sorted(fn.targetoptions.items()), sorted((fn.locals or {}).items()), locked)).encode())
    fn = getattr(fn, "py_func", fn)
    if w.repeated(id(fn)):
        return
    code = fn.__code__
    _code(w.h, code)
    if not root and _is_library(code.co_filename):
        # A callable of the standard library or an installed package is keyed by who and which version it is, not
        # walked: its helpers and constants are not the step's data. Its code and closure still count, as two
        # lambdas, or two closures from one factory, share a qualname, unless its module holds it by name; only a
        # function it closes over (a wrapper it made around the step) is the step author's to answer for. The step
        # itself is walked wherever it is installed.
        w.h.update(f"library:{fn.__module__}.{fn.__qualname__}:{_version(fn.__module__)}".encode())
        found = w.found
        for cell in () if _library_name(fn) else fn.__closure__ or ():
            try:
                contents = cell.cell_contents
            except ValueError:  # an empty cell
                w.h.update(b"<empty>")
                continue
            w.found = found if isinstance(contents, (types.FunctionType, Dispatcher)) else None
            _value(w, contents)
        w.found = found
        return
    names = _names(code)
    where = f"{code.co_filename}:{code.co_firstlineno}"
    outer = w.where  # a function reached through a container must not rename what the container holds next
    found = w.found
    if code.co_filename.startswith(_OWN_CODE):
        w.found = None  # the key still covers decikit's helpers; what they read is not the step author's to fix
    for name, cell in zip(code.co_freevars, fn.__closure__ or ()):
        try:
            contents = cell.cell_contents
        except ValueError:  # an empty cell
            w.h.update(b"<empty>")
            continue
        w.where = (name, f"closure variable of {fn.__qualname__}, {where}")
        _value(w, contents, names)
    if not root:  # the step's own defaults are params, supplied at run time, not compiled in
        w.where = (fn.__qualname__, f"default argument of {fn.__qualname__}, {where}")
        _value(w, (fn.__defaults__, tuple(sorted((fn.__kwdefaults__ or {}).items()))), names)
    refs = global_refs(code)
    for name in sorted({name for name, _ in refs}):
        if name in fn.__globals__:
            w.h.update(name.encode())
            w.where = (name, f"module global in {where}")
            value, read = fn.__globals__[name], {attr for n, attr in refs if n == name}
            if isinstance(value, types.ModuleType) and None not in read:
                _module(w, value, names, read)
            else:
                _value(w, value, names)
    w.where, w.found = outer, found


@functools.lru_cache(maxsize=None)
def _is_library(filename: str) -> bool:
    if filename.startswith("<frozen"):
        return True
    # decikit's own functions are walked: a step may call `decimal.round`, and a release changes them.
    return filename.startswith(_LIBRARY_ROOTS) and not filename.startswith(_OWN_CODE)


_distributions = functools.cache(importlib.metadata.packages_distributions)


@functools.lru_cache(maxsize=None)
def _version(module: str | None) -> str:
    top = str(module).partition(".")[0]
    try:
        if top not in sys.stdlib_module_names:
            try:
                return importlib.metadata.version(top)
            except importlib.metadata.PackageNotFoundError:
                # Installed under another name (`yaml` is PyYAML), or a namespace package spanning several: only
                # these pay the one scan of every installed distribution (about 0.5 s).
                return ",".join(map(importlib.metadata.version, sorted(set(_distributions()[top]))))
    except Exception:  # the standard library has no distribution, and a broken one is no reason to fail a build
        pass
    return sys.version.partition(" ")[0]


def _code(h: Any, code: types.CodeType) -> None:
    h.update(code.co_code)
    h.update(repr((code.co_argcount, code.co_kwonlyargcount, code.co_flags,
                   code.co_varnames, code.co_names, code.co_freevars)).encode())
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            _code(h, const)
        else:
            # A set's repr order follows its elements' hash, which the process's
            # hash seed moves, so a membership test would fingerprint differently per process.
            const = sorted(const, key=repr) if isinstance(const, (set, frozenset)) else const
            h.update(f"{type(const).__name__}:{const!r}".encode())


def _hidden(w: _Walk, kind: str, value: Any) -> None:
    from decikit.pipeline.steps import Step

    if w.found is None or isinstance(value, Step):
        return
    entry = (w.where[0], kind, type(value).__name__, w.where[1])
    # A variable holding a dict of objects is one finding, not one per object.
    if not any(e[0] == entry[0] and e[3] == entry[3] for e in w.found):
        w.found.append(entry)


def _library_name(value: Any) -> str | None:
    # `pl.col`, `random.uniform`: a callable object a library module holds, or a method of one, is part of that library.
    module = getattr(value, "__module__", None) or type(getattr(value, "__self__", value)).__module__
    home = sys.modules.get(module)
    file = getattr(home, "__file__", None)
    if home is None or not callable(value) or not (_is_library(file) if file else module in sys.stdlib_module_names):
        return None
    return next((f"library:{module}.{n}:{_version(module)}" for n, v in list(vars(home).items()) if v is value), None)


def _unkeyed(w: _Walk, value: Any) -> None:
    from decikit.pipeline.steps import Step
    from decikit.pipeline.steps._function import FunctionStep

    if isinstance(value, FunctionStep):  # called as the function it wraps, with the values bound to it as defaults
        _function(w, value.fn)
        _declared(w, tuple(sorted((k, v) for k, v in value.bound if not isinstance(v, InputRef))))
        return
    cls = type(value)
    if (dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen and cls.__module__.startswith("decikit.")
            and not isinstance(value, Step)):  # settings of decikit's own, such as `QuantileBinning(5)`
        _container(w, "settings", (cls, *(getattr(value, f.name) for f in dataclasses.fields(cls))))
        return
    if (name := _library_name(value)) is not None:
        w.h.update(name.encode())
        return
    _hidden(w, "object", value)
    w.unkeyed = w.unkeyed or (value, *w.where)


def _class(w: _Walk, cls: type) -> None:
    w.h.update(f"class:{import_path(cls)}".encode())
    if w.repeated(id(cls)):
        return
    if issubclass(cls, enum.Enum):  # a member's value is compiled in as a constant
        _container(w, "members", [(m.name, m.value) for m in cls])
    # Its body too: methods by their own code, not what they reach. A public object a project class holds is
    # reported and refused like a global; any other attribute with no content key (a private or dunder name, a
    # descriptor, the classes of decikit or a library) is machinery and is left out.
    file = getattr(sys.modules.get(cls.__module__), "__file__", None) or ""
    authored = not (_is_library(file) or file.startswith(_OWN_CODE))
    for name, attr in sorted(vars(cls).items()):
        attr = getattr(attr, "__func__", attr)  # a staticmethod or classmethod
        if isinstance(attr, types.FunctionType):
            w.h.update(name.encode())
            _code(w.h, attr.__code__)
            continue
        public = authored and (isinstance(attr, type) or not (name.startswith("_") or callable(attr)
                                                              or hasattr(type(attr), "__get__")))
        part = w.part(w.found if public and isinstance(attr, type) else None, (f"{w.where[0]}.{name}", w.where[1]))
        _value(part, attr)
        if part.unkeyed is None:
            w.h.update(f"{name}:{part.h.hexdigest()}".encode())
        elif public:
            w.unkeyed = w.unkeyed or part.unkeyed
            if not isinstance(attr, type):  # a nested class reported its own
                part.found = w.found
                _hidden(part, "object", part.unkeyed[0])


def _container(w: _Walk, kind: str, items: Any) -> None:
    # Delimited, so (1, (2,)) and ((1,), 2) differ.
    if id(items) in w.open:  # it holds itself
        _unkeyed(w, items)
        return
    w.open.add(id(items))
    w.h.update(f"{kind}[{len(items)}](".encode())
    if isinstance(items, (set, frozenset)):
        parts = [w.part(w.found, w.where) for _ in items]
        for part, item in zip(parts, items):
            _value(part, item)
            w.unkeyed = w.unkeyed or part.unkeyed
        w.h.update("".join(sorted(p.h.hexdigest() for p in parts)).encode())  # sets iterate in hash-seed order
    else:
        for item in [x for pair in items.items() for x in pair] if isinstance(items, dict) else items:
            _value(w, item)
    w.h.update(b")")
    w.open.discard(id(items))


def _frame(w: _Walk, df: pl.DataFrame) -> None:
    # ponytail: hashed on every call (~0.5 ms small, ~13 ms per million rows); memoize if big data globals show up.
    try:
        rows = df.hash_rows().to_numpy()
    except Exception:  # a dtype polars can't hash
        _unkeyed(w, df)
        return
    w.h.update(f"frame:{df.schema}:".encode())
    w.h.update(rows.data)


def global_refs(code: types.CodeType) -> set[tuple[str, str | None]]:
    """The globals a function reads, each with the attribute read straight off it: `(caps, round_down)`, or None."""
    # Not `co_names`: it also holds attribute names, and `math.log` is not a read of a global `log`.
    refs: set[tuple[str, str | None]] = set()
    ins = list(dis.get_instructions(code))
    for i, following in zip(ins, [*ins[1:], None]):
        if i.opname in ("LOAD_GLOBAL", "LOAD_NAME"):  # LOAD_NAME: in the body of a class
            refs.add((i.argval, following.argval if following and following.opname in ("LOAD_ATTR", "LOAD_METHOD") else None))
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            refs |= global_refs(const)
    return refs


def _names(code: types.CodeType) -> set[str]:
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _names(const)
    return names


def _literal(w: _Walk, value: Any) -> None:
    w.h.update(f"{type(value).__name__}:{value!r}".encode())


def _moment(w: _Walk, value: Any) -> None:
    _literal(w, value.replace(tzinfo=None))
    _value(w, value.tzinfo)  # a class of one's own can print anything


def _array(w: _Walk, value: Any) -> None:
    if value.dtype.hasobject:
        _unkeyed(w, value)
        return
    # `repr` of a dtype holds the field names and offsets its `str` leaves out.
    w.h.update(f"{type(value).__name__}:{value.dtype!r}:{value.shape}".encode())
    if value.dtype.names:  # field by field, as padding bytes are whatever was in memory
        for name in value.dtype.names:
            _array(w, value[name])
        return
    w.h.update(np.ascontiguousarray(value).view(np.uint8).data)


def _collection(w: _Walk, value: Any) -> None:
    # One read by a step can be edited in place after the build, so it is hidden state too.
    _hidden(w, "container", value)
    _container(w, type(value).__name__, value)


def _library_callable(w: _Walk, value: Any) -> None:
    # `sqrt`, `np.where`: a function in C, named by where it is imported from and that package's version.
    module, name = value.__module__, value.__name__
    if getattr(sys.modules.get(module), name, None) is not value:
        _unkeyed(w, value)
        return
    w.h.update(f"library:{module}.{name}:{_version(module)}".encode())


def _declared(w: _Walk, value: Any) -> None:
    # `param([])`, `missing_as([])` on a step this one calls: the default's value counts, but it is not state.
    found, w.found = w.found, None
    _value(w, value)
    w.found = found


def _overloads(w: _Walk, value: Overloaded) -> None:
    # `lending.instalment`: the annotations count, as they choose which overload a call runs.
    _container(w, "overloads", [(repr(f.__annotations__), f) for f in value.overloads])


def _member(w: _Walk, value: enum.Enum) -> None:
    w.h.update(f"member:{import_path(type(value))}.{value.name}:".encode())
    _value(w, value.value)  # compiled in as its value


def _module(w: _Walk, value: types.ModuleType, names: frozenset | set, read: set | None = None) -> None:
    w.h.update(f"module:{value.__name__}".encode())
    read = names if read is None else read
    if w.repeated((id(value), frozenset(read), frozenset(names))):
        return
    # `mod.f(x)` and `mod.K` read off the module: follow the attributes the function reads off it (`read`; every
    # attribute it names when that is not known, as after `m = mod`), so editing one changes the key. `__dict__`, not getattr: a module's `__getattr__` can run code or raise.
    contents, outer = getattr(value, "__dict__", {}), w.where
    for name in sorted(read):
        if name in contents and not name.startswith("__"):
            w.h.update(name.encode())
            w.where = (f"{outer[0]}.{name}", outer[1])
            _value(w, contents[name], names)
    w.where = outer


# What the key understands, by exact type: a subclass can hold or show more than its base does. Each rule hashes
# everything in the value that can change what compiled code answers. Add a kind here with a pair in
# `test_fingerprint_kinds.py` for each way two of its values can differ.
_KINDS: dict[type, Callable[[_Walk, Any], None]] = {
    **dict.fromkeys((int, float, complex, bool, str, bytes, type(None), datetime.date, datetime.timedelta,
                     datetime.timezone, ZoneInfo, Decimal, fractions.Fraction), _literal),
    **dict.fromkeys((datetime.datetime, datetime.time), _moment),
    slice: lambda w, v: _container(w, "slice", (v.start, v.stop, v.step)),
    tuple: lambda w, v: _container(w, "tuple", v),
    frozenset: lambda w, v: _container(w, "frozenset", v),
    **dict.fromkeys((list, dict, set), _collection),
    **dict.fromkeys((np.ndarray, np.recarray), _array),
    pl.DataFrame: lambda w, v: _frame(w, v),
    re.Pattern: lambda w, v: w.h.update(f"regex:{v.flags}:{v.pattern!r}".encode()),
    types.FunctionType: lambda w, v: _function(w, v),
    functools._lru_cache_wrapper: lambda w, v: _value(w, v.__wrapped__),  # the cache is not part of the code
    **dict.fromkeys((types.BuiltinFunctionType, np.ufunc, type(np.where)), _library_callable),
    _Intrinsic: lambda w, v: _function(w, v._defn),
}
# Kinds whose every value has a class of its own.
_FAMILIES: tuple[tuple[Any, Callable[[_Walk, Any], None]], ...] = (
    (Dispatcher, lambda w, v: _function(w, v)),
    (Overloaded, _overloads),
    (enum.Enum, _member),
    (type, lambda w, v: _class(w, v)),
    (np.generic, _array),
    (ParamSpec, lambda w, v: _declared(w, v.default)),
    (MissingAs, lambda w, v: _declared(w, v.fill)),
    (np.dtype, _literal),
    ((ir.Type, numba_types.Type), lambda w, v: w.h.update(f"{type(v).__name__}:{v}".encode())),
)


def _value(w: _Walk, value: Any, names: frozenset | set = frozenset()) -> None:
    if isinstance(value, types.ModuleType):
        _module(w, value, names)
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        # A namedtuple's `.cap` compiles to the index its class's field order gives.
        _container(w, f"{import_path(type(value))}{value._fields}", value)
    else:
        rule = _KINDS.get(type(value)) or next((r for kind, r in _FAMILIES if isinstance(value, kind)), _unkeyed)
        rule(w, value)
