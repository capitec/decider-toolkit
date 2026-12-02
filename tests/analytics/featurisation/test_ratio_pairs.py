from decikit.analytics.featurisation import Ratio, WindowFeature, ratio_pairs


def test_two_aggregates_give_both_orders():
    pairs = ratio_pairs(["turnover"], operations=["sum"], windows=["1mo", "3mo"])
    assert [p.name for p in pairs] == [
        "turnover_sum_1mo__per__turnover_sum_3mo",
        "turnover_sum_3mo__per__turnover_sum_1mo",
    ]


def test_grid_size_and_order_match_credit_crate():
    pairs = ratio_pairs(["x", "y"], operations=["sum", "last"], windows=["1mo", "2mo"])
    assert len(pairs) == 8 * 7
    assert [p.name for p in pairs[:2]] == ["x_sum_1mo__per__x_sum_2mo", "x_sum_1mo__per__x_last_1mo"]
    assert [p.name for p in pairs[-2:]] == ["y_last_2mo__per__y_sum_2mo", "y_last_2mo__per__y_last_1mo"]


def test_defaults():
    pairs = ratio_pairs(["a", "b"])
    assert len(pairs) == 12 * 11
    assert pairs[0] == Ratio(WindowFeature("a", "sum", "1mo"), WindowFeature("a", "sum", "3mo"))
