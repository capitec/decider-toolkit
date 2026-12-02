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
