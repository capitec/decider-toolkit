import polars as pl
import pytest

from decikit.analytics.scoring import credit_score, probability_default
from decikit.types.data_frame import PandasSeries
from tests.testing import Parameters, TestCase

test = TestCase(probability_default)


test.add_test(
    name="full_score_range_explicit_default_parameters",
    description="Verifies PD across the full score range with the default parameters given explicitly.",
    parameters=Parameters(
        credit_score={"pd": [1000, 993, 809, 759, 663, 500, 494, 346, 283, 199]},
        pdo=20,
        base_score=660,
        base_odds=15,
    ),
    expected={
        "pd": [0.0000005, 0.0000006, 0.0003811, 0.0021522, 0.0566780,
               0.9446494, 0.9545693, 0.9997183, 0.9999683, 0.9999983],
    },
)


test.add_test(
    name="non_default_base_score",
    description=(
        "Confirms PD values shift correctly when only the anchor score"
        " is changed (anchor=700, all other parameters remain default)."
    ),
    parameters=Parameters(
        credit_score={"pd": [1040, 890, 740, 590, 440, 290]},
        base_score=700,
    ),
    expected={
        "pd": [0.0000005, 0.0000921, 0.0163934, 0.7510573, 0.9981723, 0.9999899],
    },
)


test.add_test(
    name="non_default_pdo_anchor_and_base_odds",
    description=(
        "Verifies PD output when all scaling parameters are non-default"
        " (PDO=40, anchor=590, base_odds=10)."
    ),
    parameters=Parameters(
        credit_score={"pd": [1040, 890, 740, 590, 440, 290]},
        pdo=40,
        base_score=590,
        base_odds=10,
    ),
    expected={
        "pd": [0.0000411, 0.0005521, 0.0073777, 0.0909091, 0.5736397, 0.9476493],
    },
)


test.add_test(
    name="missing_scores_have_no_pd",
    description="Verifies a missing score has no PD in every form, NaN in a pandas Series included.",
    parameters=Parameters(credit_score={"pd": [660.0, None, 700.0]}),
    expected={"pd": [0.0625, None, 0.0163934]},
)


test.add_test(
    name="pandas_series_keeps_its_name",
    description="Verifies a named pandas Series of scores gives PD under the same name.",
    parameters=Parameters(
        credit_score=PandasSeries([1040, 890, 740, 590, 440, 290], name="pd"),
        pdo=40,
        base_score=590,
        base_odds=10,
    ),
    expected=PandasSeries(
        [0.0000411, 0.0005521, 0.0073777, 0.0909091, 0.5736397, 0.9476493], name="pd"
    ),
)


def test_a_whole_number_score_dispatches():
    assert probability_default(660) == probability_default(660.0) == 0.0625


def test_inverts_credit_score():
    for pd in (0.01, 0.0625, 0.3):
        assert probability_default(credit_score(pd)) == pytest.approx(pd, rel=0.05)


@pytest.mark.parametrize("engine", ["interpreted", "fused", "polars"])
def test_bound_step_matches_the_direct_call(engine):
    step = probability_default.bind(base_score=700)
    frame = pl.DataFrame({"credit_score": [740, 590, None]})

    pds = step.run(frame, engine=engine)["probability_default"].to_list()

    assert pds == [probability_default(740, base_score=700), probability_default(590, base_score=700), None]


def test_an_expression_of_several_columns_gives_one_probability_per_column():
    frame = pl.DataFrame({"a": [660, 740, None], "b": [590, None, 440]})

    assert frame.select(probability_default(pl.col("a", "b"))).equals(
        frame.select(probability_default(pl.col("a")), probability_default(pl.col("b"))))


def test_nan_is_missing_in_every_form():
    import math

    import pandas as pd

    nan = math.nan
    assert probability_default(nan) is None
    assert probability_default(pl.Series("s", [600.0, nan, None])).is_null().to_list() == [False, True, True]
    frame = pl.DataFrame({"s": [600.0, nan]}).select(probability_default(pl.col("s")))
    assert frame["s"].is_null().to_list() == [False, True]
    assert probability_default(pd.Series([600.0, nan])).isna().tolist() == [False, True]
