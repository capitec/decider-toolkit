from collections.abc import Sequence
from itertools import permutations, product

from decikit._utils.function_dispatch import decikit_function
from decikit.analytics.featurisation._ratio import Ratio
from decikit.analytics.featurisation._window_feature import WindowFeature


@decikit_function
def ratio_pairs(
    columns: Sequence[str],
    operations: Sequence[str] = ("sum", "mean"),
    windows: Sequence[str] = ("1mo", "3mo", "6mo"),
) -> list[Ratio]:
    """
    Build every candidate ratio between window aggregates of the columns.

    Each column gets every operation over every window, as a ``WindowFeature``, and
    every ordered pair of those becomes one ``Ratio``. This is a fast way to explore
    many potential predictors without writing each one by hand. Pass the result to
    ``window_features`` to compute them, or filter and extend the list first to build
    exactly the ratios you need.

    A single ratio answers a question of the form: "how does the total of column A over
    the last X months compare to the mean of column B over the last Y months?" The
    numerator and denominator may share a column, which gives trend ratios such as
    ``turnover_sum_1mo / turnover_mean_6mo``.

    Parameters
    ----------
    columns : list[str]
        The numeric columns to build ratios from.
    operations : list[str], default=("sum", "mean")
        The operations to apply over each window: ``"sum"``, ``"mean"``, ``"max"``,
        ``"min"``, ``"first"`` and ``"last"``.
    windows : list[str], default=("1mo", "3mo", "6mo")
        The look-back windows as Polars duration strings (``"3d"``, ``"2w"``, ``"3mo"``,
        ``"1y"``).

    Returns
    -------
    list[Ratio]
        One ratio per ordered pair of distinct aggregates, in the order of
        ``itertools.permutations`` over ``columns x operations x windows``.

    Notes
    -----
    The number of ratios grows quadratically: ``n`` aggregates (columns x operations x
    windows) give ``n * (n - 1)`` ratios. 8 columns, 2 operations and 3 windows already
    give 2 256. Start with a small configuration and widen it once you know which
    features are useful.

    Changed from Credit Crate: ``observation_date`` and ``group_by`` are no longer
    arguments, as they are given once to ``window_features``; ``features`` is renamed
    ``columns``.

    Examples
    --------
    >>> pairs = ratio_pairs(["turnover"], operations=["sum"], windows=["1mo", "3mo"])
    >>> [pair.name for pair in pairs]
    ['turnover_sum_1mo__per__turnover_sum_3mo', 'turnover_sum_3mo__per__turnover_sum_1mo']
    """
    aggregates = [WindowFeature(*combo) for combo in product(columns, operations, windows)]
    return [Ratio(numerator, denominator) for numerator, denominator in permutations(aggregates, 2)]
