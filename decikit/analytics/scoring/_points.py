from collections.abc import Mapping
from typing import Any

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.scoring._points_step import PointsStep, points_of
from decikit.types.bins import NanHandling, Scorecard


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


@decikit_function(bind=PointsStep.bind)
def points(
    scorecard: Scorecard,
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
    scorecard : Scorecard
        Output of ``scorecard``, or a ``Scorecard`` loaded from a file.
    record : dict[str, Any]
        The record's value per variable; a missing key is a missing value.
    nan_handling : {"missing", "error"}, default="missing"
        What a NaN value does: score as a null does, or raise a ``ValueError`` naming the variable.

    Returns
    -------
    float
        The sum of the points per variable, the record's credit score.

    Notes
    -----
    A missing value (null or NaN) scores the missing bin's points, and a value in no bin the
    scorecard's ``default_points`` for that variable. In a pipeline,
    ``points.bind(scorecard=card, output_name="card_score")`` renames the total.

    Examples
    --------
    >>> points(card, {"age": 31, "income": 4000})
    612.4
    >>> step = points.bind("card", scorecard=card)    # a PointsStep
    >>> step.run(df)["score"]
    """
    return sum(points_of(bins, record.get(name), scorecard.default_points.get(name, 0.0), nan_handling)
               for name, bins in scorecard.items())
