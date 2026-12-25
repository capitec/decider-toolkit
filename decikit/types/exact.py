"""Refuses a document's value that would be read as another kind of value."""
from __future__ import annotations

import datetime as dt
import typing as t

import numpy as np
from pydantic import WrapValidator

__all__ = ["EXACT", "refuse_converted"]

# JSON has no number for these, so a document can only hold one as text.
_NOT_FINITE = {"inf", "infinity", "nan"}
_NOT_NUMBERS = (str, bool, np.bool_, dt.date, dt.time, dt.timedelta)


def refuse_converted(given: t.Any, read: t.Any, at: str = "") -> None:
    """Raise `ValueError` where a document's `given` was turned into the number or bool in `read`.

    Text, true/false and a date are not numbers, and text is not true/false. `"inf"`, `"-inf"` and
    `"nan"` are the numbers they name, because JSON has no other way to write them. Lists and rows are
    compared item by item; `at` starts the message.

    Examples
    --------
    ```python
    refuse_converted([{"rate": "0.2"}], [{"rate": 0.2}])
    # ValueError: row 0, column 'rate': '0.2' is not a number; a value is never converted, so write it as one
    ```
    """
    if isinstance(given, (list, tuple)) and isinstance(read, (list, tuple)):
        for i, (g, r) in enumerate(zip(given, read)):
            refuse_converted(g, r, f"{at}row {i}, " if isinstance(g, dict) else at)
    elif isinstance(given, dict) and isinstance(read, dict):
        for key, g in given.items():
            refuse_converted(g, read.get(key), f"{at}column {key!r}: ")
    elif type(read) is float and isinstance(given, str) and given.strip().lower().lstrip("+-") in _NOT_FINITE:
        return
    elif (type(read) in (int, float) and isinstance(given, _NOT_NUMBERS)) or (type(read) is bool and isinstance(given, str)):
        raise ValueError(f"{at}{given!r} is not {'true or false' if type(read) is bool else 'a number'}; "
                         "a value is never converted, so write it as one")


def _exact(value: t.Any, handler: t.Callable[[t.Any], t.Any]) -> t.Any:
    read = handler(value)
    refuse_converted(value, read)
    return read


EXACT = WrapValidator(_exact)
"""`Annotated[float, EXACT]` refuses `True` and `"30"`, which pydantic reads as 1.0 and 30.0."""
