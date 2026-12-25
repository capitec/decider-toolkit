from decikit.exceptions import DecikitError


class ArrowKindError(DecikitError, TypeError):
    """A value is not one its declared type takes: text for a number, a number for a `str`.

    Carries `column`, `kind` and `arrow_type` when the Arrow import refused a whole column.
    """


class ArrowImportError(DecikitError, RuntimeError):
    """nanoarrow refused what `__arrow_c_stream__()` handed over."""


class OutOfRangeError(ArrowKindError, OverflowError):
    """A number too large for what its declared type is stored in: 2**63 for an `int`, 1e15 for a `Currency`.

    Examples
    --------
    ```python
    def double(n: int) -> int: return n * 2
    flow(double).run({"n": 2**63})   # OutOfRangeError: input 'n' is declared int but got int 9223372036854775808 ...
    ```
    """
