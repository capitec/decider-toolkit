from __future__ import annotations

import datetime
import enum
import fractions
import functools
import hashlib
import importlib.metadata
import inspect
import os
import re
import sys
import sysconfig
import types
from copy import copy
from decimal import Decimal
from typing import Any, Callable

import numpy as np
import polars as pl
from llvmlite import ir
from numba import types as numba_types
from numba.core.dispatcher import Dispatcher
from numba.extending import _Intrinsic

from decikit.pipeline._engine.params.declare import MissingAs, ParamSpec
from decikit.pipeline.registry import import_path

_LITERALS = (int, float, complex, bool, str, bytes, type(None))
_OWN_CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))) + os.sep
_LIBRARY_ROOTS = tuple({os.path.join(p, "") for p in map(sysconfig.get_paths().get, ("stdlib", "purelib", "platlib"))})
_BY_VALUE = (datetime.date, datetime.time, datetime.timedelta, datetime.tzinfo, Decimal, fractions.Fraction, np.generic)


class _Walk:
    """The state of one traversal: the hash being fed, the ids already visited and what hidden state it met.

    `where` is the (name, site) of the closure variable or global being read; `found` is collected only
    when a caller asks, so the cache key and `hidden_state` are one walk and cannot disagree.
    """

    __slots__ = ("h", "seen", "strict", "found", "where", "probe")

    def __init__(self, strict: bool = False, found: list | None = None):
        self.h = hashlib.sha256()
        self.seen: set = set()
        self.strict = strict
        self.found = found
        self.where: tuple[str, str] = ("", "")
        self.probe = False  # only asks whether a class attribute has a content key: it reports and refuses nothing


def fingerprint(fn: Callable, *, strict: bool = False) -> str:
    """A content hash of a function: what its compiled code depends on, and nothing else.

    Covers the bytecode with its constants, the argument layout (for a
    `functools.wraps` wrapper also the names it declares), closure cell
    values and the globals it reads: functions by their own content (an
    `lru_cache` wrapper by the function it wraps; one of the standard library or
    an installed package by its name, version, code and closure, not what it
    reaches), modules by name plus the
    functions, submodules and data (`mod.LIMIT` or `getattr(mod, "LIMIT")`) the function reaches through
    them, classes by `module:qualname` and their own methods and constants (an
    enum class also by its members), enum members by class, name and value, numbers,
    strings, dates, Decimals, regexes and tuples, lists, dicts and sets of those
    by value (a namedtuple also by its class and field names), numpy arrays and polars DataFrames by value. Any other object is keyed by identity, which changes
    every process; `strict=True` raises instead. Leaves out the function's
    name, file and line numbers, so renaming or moving a step keeps its
    compiled code, while editing a constant, a closure value or a global it
    reads does not.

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
    w = _Walk(strict)
    _function(w, fn, root=True)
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
    w = _Walk(found=[])
    _function(w, fn, root=True)
    return w.found


def snapshot(fn: Callable) -> Callable:
    """A copy of `fn` that keeps the values `fingerprint` reads now, whatever is edited later.

    numba reads globals, closure variables and module attributes again for each signature it compiles, and a
    large array each time the code runs. The copy holds its own: its closure cells, the modules it reaches and
    the arrays it reads are copied.

    Examples
    --------
    ```python
    kept = snapshot(capped)
    CAP = 20.0
    fingerprint(kept) == fingerprint(capped)  # False
    ```
    """
    if not isinstance(fn, types.FunctionType):  # a bound method, which njit refuses
        return fn
    names = _names(fn.__code__)
    done: dict[int, Any] = {}

    def cell(old: types.CellType) -> types.CellType:
        try:
            contents = old.cell_contents
        except ValueError:  # an empty cell
            return types.CellType()
        return types.CellType(_snapshot(contents, names, done))

    read = {n: _snapshot(fn.__globals__[n], names, done) for n in names if n in fn.__globals__}
    cells = fn.__closure__ and tuple(map(cell, fn.__closure__))
    return rebuilt(fn, read, cells)


def rebuilt(fn: Callable, globals_: dict[str, Any], cells: tuple[types.CellType, ...] | None) -> Callable:
    """`fn` over other globals and closure cells, the same function otherwise.

    Examples
    --------
    ```python
    rebuilt(capped, {"CAP": 20.0}, capped.__closure__)
    ```
    """
    kept = types.FunctionType(fn.__code__, globals_, fn.__name__, fn.__defaults__, cells)
    kept.__kwdefaults__, kept.__module__, kept.__qualname__ = fn.__kwdefaults__, fn.__module__, fn.__qualname__
    kept.__dict__.update(fn.__dict__)  # numba binds arguments by `inspect.signature`, which follows `__wrapped__`
    return kept


def _snapshot(value: Any, names: set[str], done: dict[int, Any]) -> Any:
    # Only what a kernel can hold and an edit can reach: numba refuses a list, dict or set global.
    if id(value) in done:
        return done[id(value)]
    kept = value
    if isinstance(value, (np.ndarray, np.void)):
        kept = copy(value)
        if isinstance(value, np.ndarray):
            kept.flags.writeable = value.flags.writeable  # part of its numba type
    elif type(value) is tuple or (isinstance(value, tuple) and hasattr(value, "_make")):
        items = [_snapshot(x, names, done) for x in value]
        if any(a is not b for a, b in zip(items, value)):
            kept = tuple(items) if type(value) is tuple else value._make(items)
    elif type(value) is types.ModuleType:  # a subclass may compute its attributes
        kept = done[id(value)] = types.ModuleType(value.__name__)
        # Every attribute, as a name can be worked out: `getattr(mod, NAME)`. Only those `names` has are copied too.
        vars(kept).update({n: _snapshot(x, names, done) if n in names else x for n, x in list(vars(value).items())})
    done[id(value)] = kept
    return kept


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
    compiled = root or isinstance(fn, Dispatcher)
    if isinstance(fn, Dispatcher):
        # The signatures count only when it compiles no others: a lazy one's grow with its calls.
        locked = None if fn._can_compile else sorted(map(str, fn.nopython_signatures))
        w.h.update(repr((sorted(fn.targetoptions.items()), sorted((fn.locals or {}).items()), locked)).encode())
    fn = getattr(fn, "py_func", fn)
    if id(fn) in w.seen:
        w.h.update(b"<recursive>")
        return
    w.seen.add(id(fn))
    code = fn.__code__
    _code(w.h, code)
    if compiled and (hasattr(fn, "__wrapped__") or hasattr(fn, "__signature__")):
        # numba binds the arguments by the names of the signature, here not those of the code.
        w.h.update(repr(tuple(inspect.signature(fn).parameters)).encode())
    if not root and _is_library(code.co_filename):
        # A callable of the standard library or an installed package is keyed by who and which version it is, not
        # walked: its helpers and constants are not the step's data. Its code and closure still count, as two
        # lambdas, or two closures from one factory, share a qualname; only a function it closes over (a wrapper it
        # made around the step) is the step author's to answer for. The step itself is walked wherever it is installed.
        w.h.update(f"library:{fn.__module__}.{fn.__qualname__}:{_version(fn.__module__)}".encode())
        found = w.found
        for cell in fn.__closure__ or ():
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
    for name in sorted(names):
        if name in fn.__globals__:
            w.h.update(name.encode())
            w.where = (name, f"module global in {where}")
            _value(w, fn.__globals__[name], names)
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


def _by_identity(w: _Walk, value: Any) -> None:
    _hidden(w, "object", value)
    if w.strict:
        t = type(value)
        raise ValueError(f"a {t.__module__}.{t.__qualname__} object has no content key: "
                         "it is mutable or arbitrary, so it can only be keyed by identity")
    w.h.update(f"object:{type(value).__qualname__}:{id(value)}".encode())


def _class(w: _Walk, cls: type) -> None:
    w.h.update(f"class:{import_path(cls)}".encode())
    if id(cls) in w.seen:
        return
    w.seen.add(id(cls))
    if issubclass(cls, enum.Enum):  # a member's value is compiled in as a constant
        _container(w, "members", [(m.name, m.value) for m in cls])
    # Its body too, or a step keeps the code it compiled against an edited method, constant or namedtuple
    # field. Methods by their own code, not what they reach; an attribute with no content key (a
    # descriptor, a registry) is left out, as keying it by identity would miss every other process. A public
    # object a project class holds is still reported and refused like a global; private and dunder names,
    # descriptors, callables and the classes of decikit or a library are machinery. A nested class is walked
    # like its holder, so what it holds is found too.
    file = getattr(sys.modules.get(cls.__module__), "__file__", None) or ""
    authored = not w.probe and not (_is_library(file) or file.startswith(_OWN_CODE))
    for name, attr in sorted(vars(cls).items()):
        attr = getattr(attr, "__func__", attr)  # a staticmethod or classmethod
        if isinstance(attr, types.FunctionType):
            w.h.update(name.encode())
            _code(w.h, attr.__code__)
            continue
        if authored and isinstance(attr, type):
            held = _attribute(w, name)
            _class(held, attr)
            w.h.update(f"{name}:{held.h.hexdigest()}".encode())
            continue
        part = _Walk(True)
        part.seen, part.probe = set(w.seen), True  # a copy: a failed attempt must not mark what it reached as hashed
        try:
            _value(part, attr)
        except ValueError:
            if authored and not name.startswith("_") and not callable(attr) and not hasattr(type(attr), "__get__"):
                _value(_attribute(w, name), attr)
            continue
        w.h.update(f"{name}:{part.h.hexdigest()}".encode())


def _attribute(w: _Walk, name: str) -> _Walk:
    held = _Walk(w.strict, w.found)
    held.seen, held.where = set(w.seen), (f"{w.where[0]}.{name}", w.where[1])
    return held


def _container(w: _Walk, kind: str, items: Any) -> None:
    # Delimited, so (1, (2,)) and ((1,), 2) differ; a container reaching itself is hashed once.
    w.seen.add(id(items))
    w.h.update(f"{kind}[{len(items)}](".encode())
    if isinstance(items, dict):
        flat = [x for pair in items.items() for x in pair]
    elif isinstance(items, (set, frozenset)):
        flat = sorted(_digest(item, w.strict) for item in items)  # sets iterate in hash-seed order
    else:
        flat = items
    for item in flat:
        _value(w, item)
    w.h.update(b")")
    w.seen.discard(id(items))


def _digest(value: Any, strict: bool) -> str:
    w = _Walk(strict)
    _value(w, value)
    return w.h.hexdigest()


def _frame(w: _Walk, df: pl.DataFrame) -> None:
    # ponytail: hashed on every call (~0.5 ms small, ~13 ms per million rows); memoize if big data globals show up.
    try:
        rows = df.hash_rows().to_numpy()
    except Exception:  # a dtype polars can't hash
        _by_identity(w, df)
        return
    w.h.update(f"frame:{df.schema}:".encode())
    w.h.update(rows.data)


def _names(code: types.CodeType) -> set[str]:
    names = set(code.co_names)
    by_string = not names.isdisjoint(("getattr", "hasattr"))  # `getattr(mod, "LIMIT")` reads what `mod.LIMIT` does
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _names(const)
        elif by_string and isinstance(const, str):
            names.add(const)
    return names


def _value(w: _Walk, value: Any, names: frozenset | set = frozenset()) -> None:
    h = w.h
    if isinstance(value, (types.FunctionType, Dispatcher)):
        _function(w, value)
    elif isinstance(value, types.ModuleType):
        h.update(f"module:{value.__name__}".encode())
        # `mod.f(x)` and `mod.K` read off the module: follow the attributes the function names, so editing one
        # changes the key. `__dict__`, not getattr: a module's `__getattr__` can run code or raise.
        key = (id(value), frozenset(names))
        if key in w.seen:
            return
        w.seen.add(key)
        contents = getattr(value, "__dict__", {})
        outer = w.where
        for name in sorted(names):
            # A callable other than a function (a ufunc, a bound method) is not data the step's code depends on.
            if name in contents and not name.startswith("__") and (
                    isinstance(contents[name], (types.FunctionType, Dispatcher, types.ModuleType, type))
                    or not callable(contents[name])):
                h.update(name.encode())
                w.where = (f"{outer[0]}.{name}", outer[1])
                _value(w, contents[name], names)
        w.where = outer
    elif isinstance(value, _Intrinsic):
        _function(w, value._defn)
    elif isinstance(value, (ir.Type, numba_types.Type)):
        h.update(f"{type(value).__name__}:{value}".encode())
    elif isinstance(value, functools._lru_cache_wrapper):
        _function(w, value.__wrapped__)  # the cache is not part of the code
    elif isinstance(value, types.BuiltinFunctionType) and isinstance(value.__self__, (types.ModuleType, type(None))):
        h.update(f"builtin:{value.__module__}.{value.__qualname__}".encode())
    elif isinstance(value, re.Pattern):
        h.update(f"regex:{value.flags}:{value.pattern!r}".encode())
    elif isinstance(value, enum.Enum):  # compiled in as its value
        h.update(f"member:{import_path(type(value))}.{value.name}:".encode())
        _value(w, value.value)
    elif isinstance(value, type):
        _class(w, value)
    elif isinstance(value, _LITERALS + _BY_VALUE):
        h.update(f"{type(value).__name__}:{value!r}".encode())
    elif (isinstance(value, tuple) or type(value) in (list, dict, set, frozenset)) and id(value) not in w.seen:
        # Exact types: a Counter or defaultdict is a mutable store, and a key that moves as it fills never hits.
        # A dict, list or set read by a step can be edited in place after the build, so it is hidden state too.
        t = type(value)
        if t in (list, dict, set):
            _hidden(w, "container", value)
        # A namedtuple's `.cap` compiles to the index its class's field order gives.
        _container(w, t.__name__ if t in (tuple, list, dict, set, frozenset)
                   else f"{import_path(t)}{getattr(t, '_fields', '')}", value)
    elif isinstance(value, np.ndarray) and value.dtype != object:
        # Data by value: a re-imported module's equal constant is the same step, and an in-place edit is not.
        h.update(f"ndarray:{value.dtype.str}:{value.shape}".encode())
        h.update(np.ascontiguousarray(value).view(np.uint8).data)
    elif isinstance(value, pl.DataFrame):
        _frame(w, value)
    elif isinstance(value, (ParamSpec, MissingAs)):
        _value(w, value.fill if isinstance(value, MissingAs) else value.default)  # a default's value, not its marker
    else:
        # Anything else is compiled in as whatever object it is now: key it by identity.
        _by_identity(w, value)
