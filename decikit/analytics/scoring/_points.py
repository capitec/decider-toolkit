from collections.abc import Mapping
from typing import Any

from decikit._utils.function_dispatch import decikit_function
from decikit.pipeline.steps.scorecard import PointsStep, points_of
from decikit.types.bins import NanHandling, ScoredBins


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function(bind=PointsStep.bind)
def points(
    scorecard: Mapping[str, ScoredBins],
    record: Mapping[str, Any],
    nan_handling: NanHandling = "missing",
) -> float:
    """
    Total points of one record from a scorecard: the per-record form of
    ``apply_scorecard``.

    Bound with ``.bind`` it is the pipeline's scorecard step: ``points.bind(scorecard=card)``
    returns a ``PointsStep``, which writes each variable's points to ``{variable}_points``
    and their sum to ``score``. Development and production share one kernel.

    Parameters
    ----------
    scorecard : dict[str, ScoredBins] | ScoredBins
        Output of ``scorecard``, by variable; or the ScoredBins of one variable.
    record : dict[str, Any] | float | int | str | None
        The record's value per variable (a missing key is a missing value); or, with
        one ScoredBins, the variable's value.
    nan_handling : {"missing", "error"}, default="missing"
        What a NaN value does: score as a null does, or raise a ``ValueError`` naming the variable.

    Returns
    -------
    float
        The sum of the points per variable, the record's credit score.

    Notes
    -----
    A missing value (null or NaN) scores the missing bin's points, and a value in no bin the
    variable's ``default_points``. In a pipeline, ``points.bind(scorecard=card,
    output_name="card_score")`` renames the total.

    Examples
    --------
    >>> points(card, {"age": 31, "income": 4000})
    612.4
    >>> points(card["age"], 31)
    104.1
    >>> step = points.bind("card", scorecard=card)    # a PointsStep
    >>> step.run(df)["score"]
    """
    return sum(points_of(bins, record.get(name), nan_handling) for name, bins in scorecard.items())


@points.register
def _points_one(
    scorecard: ScoredBins,
    record: float | int | str | None,
    nan_handling: NanHandling = "missing",
) -> float:
    return points_of(scorecard, record, nan_handling)
