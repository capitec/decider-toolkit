"""The disk cache of compiled functions: numba's, keyed also by the package's salt and the function's content."""
from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import Any, Callable

from numba import njit
from numba.core.caching import FunctionCache, IndexDataCacheFile, NullCache
from numba.core.dispatcher import Dispatcher

from decikit.types._numba import SALT
from decikit.pipeline._engine.compile.fingerprint import fingerprint


class _TolerantIndexFile(IndexDataCacheFile):
    def _load_index(self):
        # An index from another decikit version can name a type that has since moved; numba
        # unpickles the whole index before it compares keys, so treat any failure as empty.
        try:
            return super()._load_index()
        except Exception:
            return {}


@functools.cache
def _digest(sources: tuple[str, ...]) -> str:
    # The bytes of every Python file under these directories of the package.
    root = Path(__file__).parents[3]
    files = sorted({p for d in sources for p in (root / d).rglob("*.py")})
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest() if files else ""


class _SaltedCache(FunctionCache):
    def __init__(self, py_func, sources: tuple[str, ...] = (), key: str | None = None):
        super().__init__(py_func)
        f = self._cache_file
        self._cache_file = _TolerantIndexFile(f._cache_path, self._impl.filename_base, f._source_stamp)
        self._sources = sources
        self._key = key

    def _index_key(self, sig, codegen):
        return (*super()._index_key(sig, codegen), SALT, self._key or fingerprint(self._py_func),
                _digest(self._sources))


def cached_njit(*sources: str, **options: Any) -> Callable[[Callable], Dispatcher]:
    """`njit(**options)` for a kernel of the package, with a disk cache that an edit to its sources empties.

    `sources` are the package directories whose code compiles into the kernel (`"analytics/trees"`).
    numba's own `cache=True` keys on the function's file alone, so an edit to an overload or a helper
    in another file keeps serving the old machine code.

    Examples
    --------
    ```python
    @cached_njit("analytics/trees", "pipeline/steps/expr", no_cpython_wrapper=True)
    def walk(row, params, consts): ...
    ```
    """
    return lambda fn: attach_cache(njit(**options)(fn), fn, sources)


def attach_cache(dispatcher: Dispatcher, fn: Callable, sources: tuple[str, ...] = (),
                 key: str | None = None) -> Dispatcher:
    # numba's disk cache needs a real source file and never hits for a closure. Attached before the
    # dispatcher is shared, so no thread compiles through it half set up. `key` is the content key of what
    # it compiles, when that is not `fn` as it is now.
    if isinstance(dispatcher._cache, NullCache) and fn.__closure__ is None and os.path.isfile(fn.__code__.co_filename):
        dispatcher._cache = _SaltedCache(fn, sources, key)
    return dispatcher
