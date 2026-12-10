"""`optimise`: generate candidates, score each, keep the best per row."""
from __future__ import annotations

from typing import TypedDict

import polars as pl
import pytest

from decikit.pipeline._engine.run import FusedEngine
from decikit.pipeline.steps import branch, each, flow, optimise, step
from decikit.pipeline._engine.params import param
from decikit.types import Columnar, Struct
from decikit.exceptions import WiringError
from decikit.lab.testing import assert_equivalent

MODES = ("interpreted", "stepped", "fused")


class Item(TypedDict):
    price: float
    weight: float


@step(output="count")
def bundles(items: Columnar[Item]) -> int:
    return (1 << len(items.price)) - 1


@step(output="bundle_weight")
def bundle_weight(index: int, items: Columnar[Item]) -> float:
    w = 0.0
    for j in range(len(items.weight)):
        if (index >> j) & 1:
            w += items.weight[j]
    return w


@step(output="score")
def total(index: int, items: Columnar[Item]) -> float:
    t = 0.0
    for j in range(len(items.price)):
        if (index >> j) & 1:
            t += items.price[j]
    return t


def heavy(bundle_weight: float, max_weight: float = param(30.0)) -> bool:
    return bundle_weight > max_weight


def pipeline(disqualify=None, score="score"):
    return flow(optimise(bundles, flow(bundle_weight, total, name="evaluate"),
                         score=score, disqualify=disqualify, max_candidates=1 << 8, name="best"),
                name="order")


FRAME = pl.DataFrame({"items": [
    [{"price": 2.0, "weight": 1.0}, {"price": 5.0, "weight": 2.0}, {"price": 3.0, "weight": 20.0}],
    [],
    [{"price": 4.0, "weight": 50.0}, {"price": 1.0, "weight": 1.0}],
]})


def test_keeps_the_highest_scoring_bundle_in_every_mode():
    out = assert_equivalent(pipeline(), FRAME)
    assert out["best_index"].to_list() == [7, -1, 3]
    assert out["best_score"].to_list() == [10.0, -1e300, 5.0]
    assert out["evaluated"].to_list() == [7, 0, 3]
    assert out["disqualified"].to_list() == [0, 0, 0]


def test_a_disqualified_bundle_is_counted_and_excluded():
    exe = FusedEngine().bind(pipeline(disqualify=heavy))
    out = exe.run(FRAME)
    assert out["best_index"].to_list() == [7, -1, 2]
    assert out["disqualified"].to_list() == [0, 0, 2]


def test_an_empty_list_reads_as_no_candidates():
    exe = FusedEngine().bind(pipeline())
    got = exe.run({"items": []})
    assert got["best_index"] == -1 and got["best_score"] == -1e300
    assert got["evaluated"] == 0 and got["disqualified"] == 0


def test_a_candidate_scoring_exactly_minus_1e300_wins():
    # Regression: the seed used -1e300 as its starting threshold, so a candidate with that exact
    # score could never beat the seed and was silently excluded even with evaluated=1.
    @step(output="count")
    def _one() -> int:
        return 1

    @step(output="score")
    def _neg_floor() -> float:
        return -1e300

    result = assert_equivalent(
        flow(optimise(_one, flow(_neg_floor, name="e"), max_candidates=1, name="best"), name="p"), pl.DataFrame([{}])
    )
    assert result["best_index"].to_list() == [1]
    assert result["best_score"].to_list() == [-1e300]
    assert result["evaluated"].to_list() == [1]


def test_a_tie_keeps_the_earlier_candidate():
    frame = pl.DataFrame({"items": [[{"price": 2.0, "weight": 1.0}, {"price": 2.0, "weight": 1.0},
                                     {"price": 0.0, "weight": 1.0}]]})
    out = assert_equivalent(pipeline(), frame)
    assert out["best_index"].to_list() == [3]  # bundles {0,1} and {0,1,2} both score 4; earlier wins


def test_the_score_output_is_renamable():
    evaluate = flow(bundle_weight, total.relabel(writes={"score": "margin"}), name="evaluate")
    p = flow(optimise(bundles, evaluate, score="margin", max_candidates=1 << 8, name="best"), name="order")
    out = FusedEngine().bind(p).run(FRAME)
    assert out["best_score"].to_list() == [10.0, -1e300, 5.0]


def test_the_childrens_params_are_tunable_through_the_document():
    exe = FusedEngine().bind(pipeline(disqualify=heavy))
    assert exe.run(FRAME)["disqualified"].to_list() == [0, 0, 2]
    params = {"order": {"best": {"search": {"body": {"heavy": {"max_weight": 1.0}}}}}}
    out = exe.run(FRAME, params=params)
    # max_weight 1 disqualifies the weight-2 bundle and the weight-20 one, etc.
    assert out["disqualified"].to_list() == [6, 0, 2]


def test_a_missing_score_output_is_rejected():
    with pytest.raises(WiringError):
        optimise(bundles, flow(total, name="evaluate"), score="margin", max_candidates=8, name="best")


class Offer(TypedDict):
    total: float
    weight: float


@step(outputs=("score", "record"))
def total_with_offer(index: int, items: Columnar[Item]) -> tuple[float, Struct[Offer]]:
    t = 0.0
    w = 0.0
    for j in range(len(items.price)):
        if (index >> j) & 1:
            t += items.price[j]
            w += items.weight[j]
    return t, (t, w)


def record_pipeline():
    return flow(optimise(bundles, flow(total_with_offer, name="evaluate"),
                         max_candidates=1 << 8, name="best", record=Offer), name="order")


def test_a_record_carries_the_winners_record_and_none_when_nothing_survives():
    out = assert_equivalent(record_pipeline(), FRAME)
    assert out["best_index"].to_list() == [7, -1, 3]
    assert out["record"].to_list() == [
        {"total": 10.0, "weight": 23.0}, None, {"total": 5.0, "weight": 51.0},
    ]
    assert out["record"].dtype == pl.Struct({"total": pl.Float64, "weight": pl.Float64})


def too_heavy(record: Struct[Offer]) -> bool:
    return record["weight"] > 10.0


def test_a_record_ignores_a_disqualified_candidate():
    out = assert_equivalent(flow(optimise(bundles, flow(total_with_offer, name="evaluate"),
                                          disqualify=too_heavy, max_candidates=1 << 8,
                                          name="best", record=Offer), name="order"), FRAME)
    # Row 0's all-three bundle (weight 23) is disqualified, so {0,1} (weight 3) wins.
    assert out["best_index"].to_list()[0] == 3
    assert out["record"].to_list()[0] == {"total": 7.0, "weight": 3.0}


def test_a_record_carries_through_a_tie_to_the_earlier_candidate():
    frame = pl.DataFrame({"items": [[{"price": 2.0, "weight": 1.0}, {"price": 2.0, "weight": 1.0},
                                     {"price": 0.0, "weight": 1.0}]]})
    out = assert_equivalent(record_pipeline(), frame)
    assert out["best_index"].to_list() == [3]
    assert out["record"].to_list() == [{"total": 4.0, "weight": 2.0}]


def test_a_record_optimise_compiles_without_a_fallback():
    exe = FusedEngine(strict_compile=True).bind(record_pipeline())
    assert exe.fallbacks() == {}
    assert exe.run({"items": [{"price": 2.0, "weight": 1.0}]})["record"] == {"total": 2.0, "weight": 1.0}


def test_a_renamed_score_composes_with_a_record():
    evaluate = flow(total_with_offer.relabel(writes={"score": "margin"}), name="evaluate")
    frame = pl.DataFrame({"items": [[{"price": 5.0, "weight": 1.0}, {"price": -2.0, "weight": 1.0}]],
                          "score": [99.0]})
    p = flow(optimise(bundles, evaluate, score="margin", max_candidates=1 << 8, name="best", record=Offer),
             name="order")
    out = assert_equivalent(p, frame)
    assert out["best_index"].to_list() == [1]
    assert out["record"].to_list() == [{"total": 5.0, "weight": 1.0}]


def test_a_record_follows_a_winner_scoring_minus_infinity():
    @step(output="count")
    def _one() -> int:
        return 1

    @step(outputs=("score", "record"))
    def _floor(index: int) -> tuple[float, Struct[Offer]]:
        return float("-inf"), (42.0, 1.0)

    p = flow(optimise(_one, flow(_floor, name="e"), max_candidates=1, name="best", record=Offer), name="p")
    out = assert_equivalent(p, pl.DataFrame([{}]))
    assert out["best_index"].to_list() == [1]
    assert out["record"].to_list() == [{"total": 42.0, "weight": 1.0}]


@pytest.mark.parametrize("with_record", [False, True])
def test_a_nan_score_never_wins_and_is_counted_as_disqualified(with_record):
    @step(output="count")
    def _three() -> int:
        return 3

    @step(outputs=("score", "record"))
    def _nan_first(index: int) -> tuple[float, Struct[Offer]]:
        return (float("nan") if index == 1 else float(index)), (float(index), 0.0)

    kwargs = {"record": Offer} if with_record else {}
    p = flow(optimise(_three, flow(_nan_first, name="e"), max_candidates=3, name="best", **kwargs), name="p")
    out = assert_equivalent(p, pl.DataFrame([{}]))
    assert out.select("best_index", "best_score", "evaluated", "disqualified").to_dicts() == [
        {"best_index": 3, "best_score": 3.0, "evaluated": 2, "disqualified": 1}]
    if with_record:
        assert out["record"].to_list() == [{"total": 3.0, "weight": 0.0}]


@step(output="count")
def terms(n: int) -> int:
    return n


@step(output="score")
def closeness(index: int, w: float) -> float:
    return -abs(index - w)


def eligible(flag: bool) -> bool:
    return flag


def test_optimise_runs_inside_a_branch_arm_and_an_each_item_as_at_the_top():
    best = optimise(terms, flow(closeness, name="evaluate"), max_candidates=8, name="best")
    frame = pl.DataFrame({"n": [5, 2], "w": [3.2, 9.0], "flag": [True, False]})
    top = assert_equivalent(flow(best, name="o"), frame)
    assert top.columns == ["n", "w", "flag", "best_index", "best_score", "evaluated", "disqualified"]
    arm = assert_equivalent(flow(branch(eligible, best, modifies=["best_index"], name="b"), name="o"), frame)
    assert arm["best_index"].to_list() == [3, None]
    items = pl.DataFrame({"items": [[{"n": 5, "w": 3.2}, {"n": 2, "w": 9.0}]]},
                         schema={"items": pl.List(pl.Struct({"n": pl.Int64, "w": pl.Float64}))})
    out = assert_equivalent(flow(each("items", flow(best, name="item"), name="items"), name="o"), items)
    assert [item["best_index"] for item in out["items"][0]] == [3, 2]


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")  # a dict-returning record step runs in Python
def test_a_dict_returning_record_step_gives_none_where_nothing_survives():
    @step(output="score")
    def _gap(index: int, w: float) -> float:
        return w - index

    @step(output="record")
    def _offer(index: int, w: float) -> Struct[Offer]:
        return {"total": float(index), "weight": w}

    p = flow(optimise(terms, flow(_gap, _offer, name="e"), max_candidates=8, name="best", record=Offer), name="o")
    out = assert_equivalent(p, pl.DataFrame({"n": [2, 0, 1], "w": [1.0, 2.0, 3.0]}))
    assert out["record"].to_list() == [{"total": 1.0, "weight": 1.0}, None, {"total": 1.0, "weight": 3.0}]
