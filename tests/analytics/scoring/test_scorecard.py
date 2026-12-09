"""`scorecard` turns WOE bins and a logistic fit into points that sum to `credit_score` of the model's PD."""
import math

import numpy as np
import pandas as pd
import polars as pl
import pytest

from decikit.analytics.binning import QuantileBinning, apply_bins, fit_bins
from decikit.analytics.scoring import apply_scorecard, credit_score, points, scorecard
from decikit.pipeline.steps.scorecard import PointsStep
from decikit.types.bins import MISSING_VALUE, ScoredBin, ScoredBins, SpecialValue

COEFFICIENTS = {"age": -1.0, "income": -0.9}
INTERCEPT = -1.0


@pytest.fixture(scope="module")
def sample() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    df = pl.DataFrame({"age": rng.integers(18, 70, n), "income": rng.normal(5000, 1500, n)})
    logit = -1 - 0.04 * (df["age"] - 40) - 0.0004 * (df["income"] - 5000)
    return df.with_columns(bad=pl.Series((rng.random(n) < 1 / (1 + np.exp(-logit.to_numpy()))).astype(int)))


@pytest.fixture(scope="module")
def card(sample) -> dict[str, ScoredBins]:
    bins = {c: fit_bins(sample[c], sample["bad"], QuantileBinning(5)) for c in COEFFICIENTS}
    return scorecard(bins, COEFFICIENTS, INTERCEPT)


def test_the_points_sum_to_the_credit_score_of_the_models_pd(sample, card):
    log_odds = INTERCEPT + sum(c * apply_bins(sample[f], card[f]) for f, c in COEFFICIENTS.items())
    pd_ = pl.Series("pd", 1 / (1 + np.exp(-log_odds.to_numpy())))

    score = apply_scorecard(sample, card)["score"]

    assert score.round().cast(pl.Int32).to_list() == credit_score(pd_).to_list()


def test_a_bins_points_follow_the_formula(card):
    factor = 20 / math.log(2)
    offset = 660 - factor * math.log(15)
    b = card["age"].bins[0]

    assert b.points == pytest.approx(-(COEFFICIENTS["age"] * b.woe + INTERCEPT / 2) * factor + offset / 2)
    assert (card["age"].pdo, card["age"].base_score, card["age"].base_odds) == (20, 660, 15)


def test_a_value_in_no_bin_scores_a_neutral_woe(card):
    factor = 20 / math.log(2)
    offset = 660 - factor * math.log(15)

    assert card["age"].default_points == pytest.approx(-(INTERCEPT / 2) * factor + offset / 2)


def test_bins_and_coefficients_must_name_the_same_features(card):
    with pytest.raises(ValueError, match="no coefficient for"):
        scorecard({"age": card["age"], "x": card["income"]}, {"age": -1.0}, 0.0)


def test_the_bins_must_be_fitted(sample):
    with pytest.raises(ValueError, match="have no WOE"):
        scorecard({"age": fit_bins(sample["age"])}, {"age": -1.0}, 0.0)


def test_scored_bins_round_trip_through_json(card):
    assert ScoredBins.load(card["age"].to_json()) == card["age"]


def test_apply_scorecard_keeps_every_input_column(sample, card):
    out = apply_scorecard(sample, card)

    assert out.columns == ["age", "income", "bad", "age_points", "income_points", "score"]
    assert out["score"].to_list() == pytest.approx((out["age_points"] + out["income_points"]).to_list())
    assert apply_scorecard(sample, card, only_total=True).columns == ["age", "income", "bad", "score"]


def test_apply_scorecard_frame_types(sample, card):
    lazy = apply_scorecard(sample.lazy(), card)
    frame = sample.head(5).to_pandas()
    frame.index = [10, 11, 12, 13, 14]

    scored = apply_scorecard(frame, card)

    assert isinstance(lazy, pl.LazyFrame)
    assert isinstance(scored, pd.DataFrame) and list(scored.index) == [10, 11, 12, 13, 14]


def test_a_missing_value_scores_the_missing_bin_and_an_unseen_level_the_default():
    from decikit.analytics.binning import ManualBinning

    tiers = pl.Series("tier", ["gold", "silver", "gold", "silver"])
    bins = {"tier": fit_bins(tiers, pl.Series([0, 1, 0, 0]), ManualBinning(["gold", "silver"]))}
    card = scorecard(bins, {"tier": -1.0}, 0.0)
    missing_points = card["tier"].bins[-1].points

    out = apply_scorecard(pl.DataFrame({"tier": [None, "platinum"]}), card)

    assert out["tier_points"].to_list() == pytest.approx([missing_points, card["tier"].default_points])
    assert points(card, {"tier": None}) == pytest.approx(missing_points)
    assert points(card, {"tier": "platinum"}) == pytest.approx(card["tier"].default_points)


def test_a_nan_scores_the_missing_bins_points_in_every_form(card):
    missing = {f: b.bins[-1].points for f, b in card.items()}
    assert card["age"].bins[-1].special is not None
    frame = pl.DataFrame({"age": [math.nan, None], "income": [math.nan, None]})

    out = apply_scorecard(frame, card)

    assert out["age_points"].to_list() == pytest.approx([missing["age"]] * 2)
    assert points(card, {"age": math.nan, "income": math.nan}) == pytest.approx(sum(missing.values()))
    assert points(card["age"], math.nan) == pytest.approx(missing["age"])
    assert PointsStep.from_bins(card).run(frame)["score"].to_list() == pytest.approx(out["score"].to_list())


def test_nan_handling_error_raises_in_every_form(card):
    frame = pl.DataFrame({"age": [30.0, math.nan], "income": [1.0, 2.0]})

    with pytest.raises(Exception, match="'age' holds a NaN"):
        apply_scorecard(frame, card, nan_handling="error")
    with pytest.raises(ValueError, match="NaN"):
        points(card, {"age": math.nan}, nan_handling="error")
    with pytest.raises(ValueError, match="input 'age' is NaN"):
        points.bind(scorecard=card, nan_handling="error").run(frame)
    assert points(card, {"age": None}, nan_handling="error") == pytest.approx(points(card, {"age": None}))


def test_numeric_levels_score_a_nan_and_a_special_code_as_the_points_step_does():
    card = {"grade": ScoredBins(feature="grade", pdo=20, base_score=600, base_odds=50, default_points=7.0, bins=[
        ScoredBin(categories=[1.0, 2.0], woe=0.1, points=3.0),
        ScoredBin(special=SpecialValue(code=-999, name="unknown"), woe=0.2, points=9.0),
        ScoredBin(special=MISSING_VALUE, woe=0.0, points=1.0)])}
    frame = pl.DataFrame({"grade": [1.0, -999.0, 5.0, math.nan, None]})

    out = apply_scorecard(frame, card)["grade_points"].to_list()

    assert out == PointsStep.from_bins(card).run(frame)["grade_points"].to_list() == [3.0, 9.0, 7.0, 1.0, 1.0]
    with pytest.raises(Exception, match="'grade' holds a NaN"):
        apply_scorecard(frame, card, nan_handling="error")


def test_points_scores_one_record_as_apply_scorecard_does(sample, card):
    out = apply_scorecard(sample, card)

    for row in out.head(20).iter_rows(named=True):
        assert points(card, row) == pytest.approx(row["score"])
        assert points(card["age"], row["age"]) == pytest.approx(row["age_points"])


def test_the_points_step_gives_apply_scorecards_points(sample, card):
    step = points.bind("card", scorecard=card)
    data = sample.with_columns(pl.col("age").cast(pl.Float64)).head(200)
    data = data.with_columns(pl.when(pl.int_range(pl.len()) % 10 == 0).then(math.nan).otherwise(pl.col("age")).alias("age"),
                             pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(pl.col("income")).alias("income"))

    out = step.run(data.select("age", "income"))
    expected = apply_scorecard(data, card)

    assert type(step) is PointsStep
    for column in ("age_points", "income_points", "score"):
        assert out[column].to_list() == pytest.approx(expected[column].to_list())
