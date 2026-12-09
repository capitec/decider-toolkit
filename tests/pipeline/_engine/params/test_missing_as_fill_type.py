import pytest

from decikit.exceptions import IRError
from decikit.pipeline import flow, missing_as


def whole_fill_for_int(term: int = missing_as(2.5)) -> float:
    return float(term)


def text_fill_for_float(rate: float = missing_as("a")) -> float:
    return rate


def number_fill_for_str(name: str = missing_as(1)) -> str:
    return name


def int_fill_for_float(rate: float = missing_as(0)) -> float:
    return rate


def float_fill_for_nullable_int(term: int | None = missing_as(2.5)) -> float:
    return float(term)


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused"])
@pytest.mark.parametrize("step", [whole_fill_for_int, text_fill_for_float, number_fill_for_str,
                                  float_fill_for_nullable_int])
def test_fill_of_the_wrong_type_is_refused(step, engine):
    with pytest.raises(IRError, match="missing_as"):
        flow(step).compile(engine)


def test_int_fill_for_a_float_input_is_accepted():
    assert flow(int_fill_for_float).run({"rate": None})["int_fill_for_float"] == 0.0
