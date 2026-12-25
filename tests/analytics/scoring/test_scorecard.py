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


@pytest.mark.parametrize("to_frame", [pl.DataFrame, pl.LazyFrame, lambda data: pl.DataFrame(data).to_pandas()],
                         ids=["polars", "lazy", "pandas"])
def test_only_total_leaves_an_input_points_column_alone(card, to_frame):
    data = {"age": [25, 60], "income": [4000.0, 6000.0], "age_points": [1.5, 2.5]}

    out = apply_scorecard(to_frame(data), card, only_total=True)

    out = pl.from_pandas(out) if isinstance(out, pd.DataFrame) else out.lazy().collect()
    totals = [points(card, {"age": 25, "income": 4000.0}), points(card, {"age": 60, "income": 6000.0})]
    assert out.columns == ["age", "income", "age_points", "score"]
    assert out["age_points"].to_list() == [1.5, 2.5]
    assert out["score"].to_list() == pytest.approx(totals)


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


def _card(*bins) -> ScoredBins:
    return ScoredBins(feature="x", pdo=20, base_score=600, base_odds=50, default_points=-1.0,
                      bins=[*bins, ScoredBin(special=MISSING_VALUE, woe=0.0, points=40.0)])


def _bin(points, **kind) -> ScoredBin:
    return ScoredBin(woe=0.0, points=points, **kind)


INTERVALS = _card(_bin(10.0, upper_bound=600), _bin(20.0, lower_bound=600),
                  _bin(30.0, special=SpecialValue(code=-999, name="unknown")))
LEVELS = _card(_bin(10.0, categories=["gold"]), _bin(20.0, categories=["silver", "NaN"]),
               _bin(30.0, special=SpecialValue(code="N/A", name="unknown")))
CODES = _card(_bin(30.0, special=SpecialValue(code=-999, name="unknown")))
MIXED = _card(_bin(10.0, categories=[1, "NaN"]), _bin(20.0, categories=[2]))
NUMERIC_FLAGS = _card(_bin(10.0, categories=[False]), _bin(20.0, categories=[True]))
FLAG_CUT = _card(_bin(10.0, upper_bound=0.5), _bin(20.0, lower_bound=0.5))
FLAG_CUT_CODE = _card(*FLAG_CUT.bins[:2], _bin(30.0, special=SpecialValue(code=1, name="one")))
FLAG_CUT_TEXT = _card(*FLAG_CUT.bins[:2], _bin(30.0, special=SpecialValue(code="true", name="yes")))
FLAGS = _card(_bin(10.0, categories=["false"]), _bin(20.0, categories=["true"]))
# (bins, value, column dtype, apply_bins index, points); a value in no bin is the missing bin's to apply_bins
# and default_points (-1) to a scorecard.
CASES = {
    "intervals-nan": (INTERVALS, math.nan, pl.Float64, 3, 40.0),
    "intervals-null": (INTERVALS, None, pl.Float64, 3, 40.0),
    "intervals-code": (INTERVALS, -999, pl.Int64, 2, 30.0),
    "intervals-value": (INTERVALS, 620.0, pl.Float64, 1, 20.0),
    "levels-nan": (LEVELS, math.nan, pl.Float64, 3, 40.0),
    "levels-null": (LEVELS, None, pl.String, 3, 40.0),
    "levels-text-NaN": (LEVELS, "NaN", pl.String, 1, 20.0),
    "levels-code": (LEVELS, "N/A", pl.String, 2, 30.0),
    "levels-unseen": (LEVELS, "zzz", pl.String, 3, -1.0),
    "codes-nan": (CODES, math.nan, pl.Float64, 1, 40.0),
    "codes-code": (CODES, -999, pl.Int64, 0, 30.0),
    "codes-float-code": (CODES, -999.0, pl.Float64, 0, 30.0),
    "codes-in-no-bin": (CODES, 5.0, pl.Float64, 1, -1.0),
    "mixed-nan": (MIXED, math.nan, pl.Float64, 2, 40.0),
    "mixed-null": (MIXED, None, pl.Float64, 2, 40.0),
    "mixed-text-NaN": (MIXED, "NaN", pl.String, 0, 10.0),
    "mixed-text-nan": (MIXED, "nan", pl.String, 2, -1.0),
    "mixed-int": (MIXED, 1, pl.Int64, 0, 10.0),
    "mixed-float": (MIXED, 2.0, pl.Float64, 1, 20.0),
    "mixed-bool": (MIXED, True, pl.Boolean, 2, -1.0),
    "numeric-flags-true": (NUMERIC_FLAGS, True, pl.Boolean, 1, 20.0),
    "numeric-flags-false": (NUMERIC_FLAGS, False, pl.Boolean, 0, 10.0),
    "intervals-true": (FLAG_CUT, True, pl.Boolean, 1, 20.0),
    "intervals-false": (FLAG_CUT, False, pl.Boolean, 0, 10.0),
    "intervals-bool-null": (FLAG_CUT, None, pl.Boolean, 2, 40.0),
    "intervals-code-true": (FLAG_CUT_CODE, True, pl.Boolean, 2, 30.0),
    "intervals-code-false": (FLAG_CUT_CODE, False, pl.Boolean, 0, 10.0),
    "intervals-text-true": (FLAG_CUT_TEXT, True, pl.Boolean, 2, 30.0),
    "intervals-text-false": (FLAG_CUT_TEXT, False, pl.Boolean, 0, 10.0),
    "flags-true": (FLAGS, True, pl.Boolean, 1, 20.0),
    "flags-false": (FLAGS, False, pl.Boolean, 0, 10.0),
    "flags-null": (FLAGS, None, pl.Boolean, 2, 40.0),
}
ENGINES = ("interpreted", "stepped", "fused", "polars")


def _first(value):
    return value[0] if isinstance(value, pl.Series) else value


@pytest.mark.parametrize("nan_handling", ["missing", "error"])
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_every_entry_point_bins_and_scores_a_value_alike(case, nan_handling):
    bins, value, dtype, index, expected = case
    frame = pl.DataFrame({"x": pl.Series("x", [value], dtype=dtype)})
    shapes = {"frame": frame, "record": {"x": value}}
    indexes = {
        "scalar": lambda: apply_bins(value, bins, to="index", nan_handling=nan_handling),
        "series": lambda: apply_bins(frame["x"], bins, to="index", nan_handling=nan_handling)[0],
        "expr": lambda: frame.select(apply_bins(pl.col("x"), bins, to="index", nan_handling=nan_handling)).item(),
        **{f"bins-step-{e}-{s}": lambda e=e, d=d: _first(apply_bins.bind(bins=bins, to="index", nan_handling=nan_handling)
           .compile(e).run(d)["x_index"]) for e in ENGINES for s, d in shapes.items()},
    }
    scores = {
        "points": lambda: points(bins, value, nan_handling=nan_handling),
        "apply_scorecard": lambda: apply_scorecard(frame, {"x": bins}, nan_handling=nan_handling)["x_points"][0],
        **{f"points-step-{e}-{s}": lambda e=e, d=d: _first(PointsStep.from_bins(bins, nan_handling=nan_handling)
           .compile(e).run(d)["x_points"]) for e in ENGINES for s, d in shapes.items()},
    }
    refuses = isinstance(value, float) and math.isnan(value) and nan_handling == "error"

    for name, run in {**indexes, **scores}.items():
        if refuses:
            with pytest.raises(ValueError, match="NaN"):
                run()
        else:
            assert run() == (index if name in indexes else expected), name


def _cut_beside(code) -> ScoredBins:
    return _card(_bin(10.0, upper_bound=0.5), _bin(20.0, lower_bound=0.5), _bin(30.0, special=SpecialValue(code="N/A", name="unknown")),
                 _bin(50.0, special=SpecialValue(code=code, name="other")))


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
@pytest.mark.parametrize("bins, flag, index, expected", [
    pytest.param(FLAGS, True, 1, 20.0, id="true"),
    pytest.param(FLAGS, False, 0, 10.0, id="false"),
    pytest.param(MIXED, True, 2, -1.0, id="in-no-text-level"),
    pytest.param(_cut_beside(-999), True, 1, 20.0, id="true-in-an-interval"),
    pytest.param(_cut_beside(-999), False, 0, 10.0, id="false-in-an-interval"),
    pytest.param(_cut_beside(1), True, 1, 20.0, id="in-an-interval-not-the-code-1"),
    pytest.param(_cut_beside("true"), True, 3, 50.0, id="in-a-text-code-before-an-interval"),
])
def test_a_numpy_bool_in_a_record_scores_as_a_bool(bins, flag, index, expected, engine):
    assert apply_scorecard(pl.DataFrame({"x": [flag]}), {"x": bins})["x_points"][0] == expected
    for value in (np.bool_(flag), flag):
        record = {"x": value}

        assert points({"x": bins}, record) == expected
        assert PointsStep.from_bins(bins).compile(engine).run(record)["x_points"] == expected
        assert apply_bins.bind(bins=bins, to="index").compile(engine).run(record)["x_index"] == index
