from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict

from decikit.types.exact import EXACT

__all__ = ["MISSING_VALUE", "SpecialValue"]


class SpecialValue(BaseModel):
    """A code that marks a record apart from real values, such as "no bureau record".

    `code` is the raw value in the data; `None` means the value is missing (null).
    Make your own by creating another instance (or subclassing for a shared base).

    Examples
    --------
    ```python
    NO_BUREAU = SpecialValue(name="no_bureau", code=-999)
    Bin(special=NO_BUREAU)
    ```
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    code: Annotated[int | float | str | None, EXACT] = None


MISSING_VALUE = SpecialValue(name="missing")
"""A null in the data."""
