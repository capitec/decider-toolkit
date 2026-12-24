from decikit.analytics.scoring import credit_score
from decikit.types.data_frame import PandasSeries
from tests.testing import Parameters, TestCase


test = TestCase(credit_score)


test.add_test(
    name="precision_6_decimals_default_parameters",
    description=(
        "Verifies score output using near-boundary PD values"
        " (6-decimal precision) with implicit default parameters."
    ),
    parameters=Parameters(
        probability_default={
            "pd": [0.0000001, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9999999]
        },
    ),
    expected={
        "pd": [1047, 645, 622, 606, 594, 582, 570, 557, 542, 518, 117],
    },
)


test.add_test(
    name="default_parameters_provided",
    description=(
        "Confirms that explicitly supplying the default parameter "
        "values produces identical scores to omitting them."
    ),
    parameters=Parameters(
        probability_default={
            "pd": [0.0000001, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9999999]
        },
        pdo=20,
        base_score=660,
        base_odds=15,
    ),
    expected={
        "pd": [1047, 645, 622, 606, 594, 582, 570, 557, 542, 518, 117],
    },
)


test.add_test(
    name="changing_parameters",
    description="Verifies that a non-default base_score=700 shifts every score by 40 points.",
    parameters=Parameters(
        probability_default={
            "pd": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9999999]
        },
        pdo=20,
        base_score=700,
        base_odds=15,
    ),
    expected={
        "pd": [685, 662, 646, 634, 622, 610, 597, 582, 558, 157],
    },
)


# A column always has a name, so the unnamed series is one direct call: the pandas overload only.
test.add_test(
    name="pandas_series_without_name",
    description=(
        "Verifies that a pandas Series without a name scores as expected"
        " with a non-default base_score=100."
    ),
    parameters=Parameters(
        probability_default=PandasSeries([0.1, 0.2]),
        base_score=100,
    ),
    expected=PandasSeries([85, 62]),
)


def test_an_expression_of_several_columns_gives_one_score_per_column():
    import polars as pl

    frame = pl.DataFrame({"a": [0.01, 0.05, None], "b": [0.5, None, 1.0]})

    scores = frame.select(credit_score(pl.col("a", "b")))

    assert scores.to_dict(as_series=False) == {"a": [714, 667, None], "b": [582, None, credit_score(1.0)]}


def test_nan_is_missing_in_every_form():
    import math

    import pandas as pd
    import polars as pl

    nan = math.nan
    assert credit_score(nan) is None
    assert credit_score(pl.Series("p", [0.05, nan, None])).is_null().to_list() == [False, True, True]
    frame = pl.DataFrame({"p": [0.05, nan]}).select(credit_score(pl.col("p")))
    assert frame["p"].is_null().to_list() == [False, True]
    assert credit_score(pd.Series([0.05, nan])).isna().tolist() == [False, True]


def test_a_pandas_series_keeps_its_index():
    import pandas as pd

    scores = credit_score(pd.Series([0.5, 0.01, 0.2], index=[7, 3, 5], name="pd"))

    assert (list(scores.index), scores.tolist(), scores.name) == ([7, 3, 5], [582, 714, 622], "pd")
