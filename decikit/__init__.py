"""decikit: decision pipelines from plain Python functions, run over polars frames or single records.

Start here: `decikit guide` prints the getting-started guide (`decikit/GUIDE.md`
in the installed package). The building blocks live in the sub-packages:

- `decikit.pipeline`: steps (`flow`, `dag`, `branch`, `loop`, ...), `param`, the engines and `load_flow`
- `decikit.analytics`: model-development functions (binning, scoring, metrics, ...)
- `decikit.types`: the value types a step declares (`Text`, `Currency`, `Columnar`, `Percent`, ...)
- `decikit.lab`: work on a flow away from serving: `describe`, `data`, `checks`, `diff`, `testing`, `experiments`, `debug`, `trace`

Quickstart:

```python
from decikit.pipeline import flow, param
```

Build, wiring, params and missing-input errors are `DecikitError`s
(`decikit.exceptions` has the subclasses); they stay importable from here.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _version

from decikit.exceptions import DecikitError, FallbackWarning, HiddenStateWarning, ShadowedTableWarning, StrictCompileError

try:
    __version__ = _version("decikit")
except PackageNotFoundError:  # a source checkout that was never installed
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    # errors
    "DecikitError", "FallbackWarning", "HiddenStateWarning", "ShadowedTableWarning", "StrictCompileError",
]
