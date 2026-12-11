"""`ScoredVariable.value_of` scores one value as the bins and points steps do, and v0.1.1 documents still load."""
import math

import polars as pl
import pytest

from decikit.analytics.binning import BinsStep, apply_bins
from decikit.analytics.binning.schema import ScoredVariable
from decikit.analytics.scoring import PointsStep
from decikit.pipeline import ConfigurableStep
from decikit.types.bins import MISSING_VALUE, Bin, Bins, FeatureBins, Scorecard, SpecialValue

NUMBERS = FeatureBins(feature="x", bins=[
    Bin(upper_bound=600, woe=-0.5, points=10.0), Bin(lower_bound=600, woe=0.5, points=20.0),
    Bin(special=SpecialValue(code=-999, name="unknown"), woe=0.1, points=30.0),
    Bin(special=MISSING_VALUE, woe=0.0, points=40.0)])
LEVELS = FeatureBins(feature="x", bins=[
    Bin(categories=("gold",), woe=0.3, points=10.0), Bin(categories=("silver", "bronze"), woe=-0.3, points=20.0),
    Bin(special=MISSING_VALUE, woe=0.0, points=40.0)])
VALUES = {"numbers": (NUMBERS, [550.0, 620.0, -999.0, None, math.nan]),
          "levels": (LEVELS, ["gold", "bronze", None])}


@pytest.mark.parametrize("bins, values", VALUES.values(), ids=VALUES.keys())
def test_value_of_gives_the_points_steps_points(bins, values):
    variable = ScoredVariable.from_bins(bins, "x", default=-1.0, output="{variable_name}_points")
    step = PointsStep.from_bins(Scorecard(features={"x": bins}, default_points={"x": -1.0}))

    expected = step.run(pl.DataFrame({"x": values}, strict=False))["x_points"].to_list()

    assert [variable.value_of(v) for v in values] == expected


@pytest.mark.parametrize("bins, values", VALUES.values(), ids=VALUES.keys())
def test_value_of_with_index_values_gives_apply_bins_index(bins, values):
    (variable,) = BinsStep.from_bins(Bins.of(x=bins), to="index").variables

    assert [variable.value_of(v) for v in values] == [apply_bins({"x": v}, Bins.of(x=bins), to="index")["x"] for v in values]


def test_value_of_builds_its_kernel_tables_once():
    variable = ScoredVariable.from_bins(NUMBERS, "x")

    variable.value_of(1.0)
    tables = variable._scorer
    variable.value_of(2.0)

    assert variable._scorer is tables
    assert "_scorer" not in variable.model_dump()


def test_value_of_scores_a_param_at_its_default():
    variable = ScoredVariable.model_validate({
        "variable_name": "x", "default": {"value": 0},
        "bins": [{"value": 5, "upper_bound": {"param": "edge", "default": 25}},
                 {"value": 10, "lower_bound": {"param": "edge", "default": 25}}]})

    assert (variable.value_of(20), variable.value_of(30)) == (5.0, 10.0)


def test_value_of_raises_on_a_nan_with_nan_handling_error():
    variable = ScoredVariable.from_bins(NUMBERS, "x", nan_handling="error")

    with pytest.raises(ValueError, match="input 'x' is NaN"):
        variable.value_of(math.nan)


# Documents as v0.1.1 wrote them, when both steps lived in decikit.pipeline.steps.scorecard: no nan_handling field.
V011_SCORECARD = {
    "type": "scorecard", "name": "card", "output_name": "score",
    "variables": [
        {"type": "scored", "variable_name": "age", "default": {"value": 0.0}, "missing": {"value": -10.0},
         "bins": [{"value": 5.0, "upper_bound": 25.0}, {"value": 15.0, "lower_bound": 25.0}]},
        {"type": "adjusted", "scale": 2.0, "offset": 1.0,
         "variable": {"type": "scored", "variable_name": "tier", "default": {"value": 0.0},
                      "bins": [{"value": 3.0, "items": ["gold"]}]}},
        {"type": "constant", "score": 600.0, "output_name": "base"},
    ],
}
V011_BINS = {
    "type": "bins", "name": "age_woe",
    "variable": {"type": "scored", "variable_name": "age", "value_output_name": "{variable_name}_woe",
                 "default": {"value": 0.0}, "missing": {"value": 0.0},
                 "bins": [{"value": -0.4, "upper_bound": 25.0}, {"value": 0.3, "lower_bound": 25.0}]},
}


def test_a_v0_1_1_scorecard_document_loads_and_scores_the_same():
    card = ConfigurableStep.load(V011_SCORECARD)
    out = card.run(pl.DataFrame({"age": [20.0, 40.0, None], "tier": ["gold", "silver", "gold"]}))

    assert type(card) is PointsStep
    assert out["age_score"].to_list() == [5.0, 15.0, -10.0]
    assert out["tier_adjusted_score"].to_list() == [7.0, 1.0, 7.0]
    # The total adds each variable's output: an adjusted variable counts once, adjusted.
    assert out["score"].to_list() == [5.0 + 7.0 + 600.0, 15.0 + 1.0 + 600.0, -10.0 + 7.0 + 600.0]
    assert ConfigurableStep.load(card.model_dump_json()) == card


def test_a_v0_1_1_bins_document_loads_and_maps_the_same():
    step = ConfigurableStep.load(V011_BINS)

    assert type(step) is BinsStep
    assert step.run(pl.DataFrame({"age": [20.0, 40.0, None]}))["age_woe"].to_list() == [-0.4, 0.3, 0.0]
