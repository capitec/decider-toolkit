"""Registers the numba overloads for the value types and salts numba's disk cache with them."""
import hashlib
from pathlib import Path

from decikit import __version__
from decikit.types import _operators as _float_operators  # noqa: F401  (imported for its registrations)
from decikit.types.decimal import _operators as _decimal_operators  # noqa: F401  (imported for its registrations)
from decikit.types.text import _operators as _text_operators  # noqa: F401  (imported for its registrations)

_TYPES = Path(__file__).resolve().parent

# Numba keys a disk-cached step by its own bytecode only, so a change to an overload or a span type
# would otherwise keep serving stale machine code. Found by walking, so a new file is covered.
_FILES = sorted(
    {*_TYPES.rglob("_numba.py"), *_TYPES.rglob("_operators.py"), _TYPES / "numba_intrinsics.py"},
    key=lambda p: p.relative_to(_TYPES).as_posix(),
)

# The version covers released installs; the file hash covers editable installs, where the code
# changes under an unchanged version. Once nobody develops against an editable install (or the
# cache is cleared by hand there), the hash and `_FILES` can be deleted and the version kept.
SALT = f"{__version__}-{hashlib.sha256(b''.join(p.read_bytes() for p in _FILES)).hexdigest()}"
