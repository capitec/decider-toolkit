from dataclasses import dataclass

SUPPORTED_OPERATIONS: tuple[str, ...] = ("sum", "mean", "max", "min", "first", "last")
"""Operations `window_features` computes today."""

PLANNED_OPERATIONS: tuple[str, ...] = (
    "median", "std", "count", "slope", "cv", "lag", "delta", "growth", "time_since", "current_run", "longest_run",
)
"""Operations of the specification that are not built yet (Phase 2)."""


@dataclass(frozen=True, slots=True)
class WindowFeature:
    """
    One feature: an operation on a column over a look-back window.

    Several of them are given to ``window_features``, which adds one column per feature.
    The window looks back from the observation date and includes it, ``(t - window, t]``.

    Parameters
    ----------
    feature : str
        Column to calculate on.
    operation : str
        How the window is summarised: ``"sum"``, ``"mean"``, ``"max"``, ``"min"``,
        ``"first"`` (earliest value in the window) or ``"last"`` (latest value).
    window : str | None, default=None
        Look-back window as a Polars duration string, for example ``"3d"``, ``"2w"``,
        ``"3mo"`` or ``"1y"``. ``None`` uses all history up to the observation date.

    Attributes
    ----------
    name : str
        The output column name, ``{feature}_{operation}_{window}``, or
        ``{feature}_{operation}_all`` without a window.

    Raises
    ------
    NotImplementedError
        For an operation of the specification that is planned for Phase 2 (``median``,
        ``std``, ``count``, ``slope``, ``cv``, ``lag``, ``delta``, ``growth``,
        ``time_since``, ``current_run``, ``longest_run``).
    ValueError
        For any other unknown operation.

    Notes
    -----
    Changed from Credit Crate: was ``Rolling``, a named tuple. It is now a frozen
    dataclass, the window is optional (all history), and it no longer carries a date or
    account, which are given once to ``window_features``.

    Examples
    --------
    >>> WindowFeature("turnover", "mean", "6mo").name
    'turnover_mean_6mo'
    >>> WindowFeature("arrears", "max").name
    'arrears_max_all'
    """

    feature: str
    operation: str
    window: str | None = None

    def __post_init__(self) -> None:
        if self.operation in SUPPORTED_OPERATIONS:
            return
        if self.operation in PLANNED_OPERATIONS:
            raise NotImplementedError(
                f"WindowFeature operation {self.operation!r} is planned for Phase 2; "
                f"supported operations are {', '.join(SUPPORTED_OPERATIONS)}"
            )
        raise ValueError(f"unknown WindowFeature operation {self.operation!r}; "
                         f"supported operations are {', '.join(SUPPORTED_OPERATIONS)}")

    @property
    def name(self) -> str:
        return f"{self.feature}_{self.operation}_{'all' if self.window is None else self.window}"
