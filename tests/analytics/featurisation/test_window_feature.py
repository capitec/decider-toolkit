import pytest

from decikit.analytics.featurisation import Ratio, WindowFeature


def test_name_with_window():
    assert WindowFeature("turnover", "mean", "6mo").name == "turnover_mean_6mo"


def test_name_without_window_is_all():
    assert WindowFeature("arrears", "max").name == "arrears_max_all"


def test_ratio_name():
    ratio = Ratio(WindowFeature("t", "last", "1mo"), WindowFeature("t", "mean", "6mo"))
    assert ratio.name == "t_last_1mo__per__t_mean_6mo"


def test_frozen_and_hashable():
    feature = WindowFeature("x", "sum", "1mo")
    with pytest.raises(AttributeError):
        feature.window = "2mo"  # type: ignore[misc]
    assert feature == WindowFeature("x", "sum", "1mo")
    assert len({feature, WindowFeature("x", "sum", "1mo")}) == 1


@pytest.mark.parametrize("operation", ["median", "std", "count", "slope", "cv", "lag", "delta", "growth",
                                       "time_since", "current_run", "longest_run"])
def test_phase_two_operations_raise_not_implemented(operation):
    with pytest.raises(NotImplementedError, match="Phase 2"):
        WindowFeature("x", operation, "3mo")


def test_unknown_operation_raises_value_error():
    with pytest.raises(ValueError, match="sum, mean, max, min, first, last"):
        WindowFeature("x", "mode")
