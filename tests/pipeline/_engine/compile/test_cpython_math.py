"""`round(x, n)` inside kernels gives CPython's answers, so every mode agrees."""
import math
import random

import polars as pl
import pytest
from numba import njit

from decikit.pipeline.steps import flow
from decikit.pipeline._engine import Engine
from decikit.types.decimal._operators import cpython_round

# Decimal halves: the double sits just below or above the .5 (or on it, 0.125),
# and numba's scale-round-unscale gets some of them wrong (2.675, 1234.565).
HALVES = [2.675, 0.125, 0.375, 1.005, 1.015, 8.345, 0.285, 1234.565, -2.675, -0.125, -0.001]


@njit
def _kernel_round(x, n):
    return round(x, n)


def cents(amount: float) -> float:
    return round(amount, 2)


def test_known_disagreeing_halves_round_like_cpython_in_every_mode():
    frame = pl.DataFrame({"amount": HALVES})
    want = [round(x, 2) for x in HALVES]
    for mode in ("interpreted", "stepped", "fused"):
        assert Engine.resolve(mode)().bind(flow(cents)).run(frame)["cents"].to_list() == want, mode


def test_kernel_round_matches_cpython_on_random_values_and_digits():
    rng = random.Random(7)
    for _ in range(20_000):
        n = rng.randint(-6, 10)
        x = rng.choice([rng.uniform(-1e6, 1e6), round(rng.uniform(-1e4, 1e4), rng.randint(0, 6)),
                        rng.uniform(-1, 1) * 10 ** rng.randint(-20, 20)])
        got, want = _kernel_round(x, n), round(x, n)
        assert got == want and math.copysign(1, got) == math.copysign(1, want), (x, n, got, want)


def test_edge_values_round_like_cpython():
    for x, n in [(2.5, 0), (-2.5, 0), (-0.0, 2), (1250.0, -2), (1350.0, -2), (-1250.0, -2),
                 (7.0621925386166184e16, -1), (495172.47519245883, 10), (1.7e308, 2), (math.inf, 2)]:
        assert _kernel_round(x, n) == round(x, n) == cpython_round(x, n), (x, n)
    assert math.isnan(_kernel_round(math.nan, 2))


@njit
def _kernel_pow(x, n):
    return x ** n


@njit
def _kernel_builtin_pow(x, n):
    return pow(x, n)


@njit
def _kernel_math_pow(x, n):
    return math.pow(x, n)


def annual_rate(monthly: float) -> float:
    return (1.0 + monthly) ** 12 - 1.0


def annual_rate_builtin(monthly: float) -> float:
    return pow(1.0 + monthly, 12) - 1.0


def annual_rate_math(monthly: float) -> float:
    return math.pow(1.0 + monthly, 12) - 1.0


@pytest.mark.parametrize("kernel", [_kernel_pow, _kernel_builtin_pow, _kernel_math_pow])
def test_kernel_float_to_an_int_power_matches_cpython_on_random_values(kernel):
    rng = random.Random(3)
    for _ in range(5_000):
        x, n = rng.uniform(-3, 3), rng.randint(-40, 400)
        assert kernel(x, n) == x ** n, (x, n)


@pytest.mark.parametrize("fn", [annual_rate, annual_rate_builtin, annual_rate_math])
def test_float_to_an_int_power_matches_cpython_in_every_mode(fn):
    frame = pl.DataFrame({"monthly": [0.3 / 12, 0.2675 / 12, 0.0123]})
    want = [fn(x) for x in frame["monthly"]]
    for mode in ("interpreted", "stepped", "fused"):
        assert Engine.resolve(mode)().bind(flow(fn)).run(frame)[fn.__name__].to_list() == want, mode
    for engine in ("interpreted", "stepped", "fused", "polars"):
        assert flow(fn, name="p").compile(engine).run({"monthly": 0.0123})[fn.__name__] == want[2], engine


def test_kernel_math_pow_of_two_ints_matches_cpython():
    rng = random.Random(5)
    for _ in range(5_000):
        x, n = rng.choice([-1, 1]) * rng.randint(1, 1000), rng.randint(-40, 40)
        assert _kernel_math_pow(x, n) == math.pow(x, n), (x, n)


def inverse(n: int) -> float:
    return n ** -1


def power(n: int, k: int) -> int:
    return n ** k


def builtin_inverse(n: int) -> float:
    return pow(n, -1)


def builtin_power(n: int, k: int) -> int:
    return pow(n, k)


def builtin_power_modulo(n: int, k: int) -> int:
    return pow(n, k, 97)


def builtin_float_power(x: float, k: int) -> float:
    return pow(x, k)


def math_float_power(x: float, k: int) -> float:
    return math.pow(x, k)


def square(n: int) -> int:
    return n ** 2


def high_power(n: int) -> int:
    return n ** 39


def over_power(n: int) -> int:
    return n ** 40


def float_power(x: float, k: int) -> float:
    return x ** k


def float_result_power(n: int, k: int) -> float:
    return n ** k


def power_bits(n: int, k: int) -> int:
    return (n ** k) & 255


COMPILED = ["stepped", "fused"]
ALL_MODES = ["interpreted", *COMPILED]


def run_mode(mode, fn, frame, **kwargs):
    return Engine.resolve(mode)(**kwargs).bind(flow(fn)).run(frame)[fn.__name__].to_list()


@pytest.mark.parametrize("mode", COMPILED)
def test_an_int_to_an_int_power_is_exact_above_2_to_53_in_the_kernel(mode):
    frame = pl.DataFrame({"n": [3, -3], "k": [39, 39]})
    assert run_mode(mode, high_power, frame, strict_compile=True) == [3 ** 39, (-3) ** 39]
    assert run_mode(mode, power, frame, strict_compile=True) == [3 ** 39, (-3) ** 39]
    assert run_mode(mode, power_bits, frame, strict_compile=True) == [3 ** 39 & 255, (-3) ** 39 & 255]
    assert run_mode(mode, square, frame, strict_compile=True) == [9, 9]


@pytest.mark.parametrize("mode", COMPILED)
@pytest.mark.parametrize("fn", [power, builtin_power])
def test_int_power_edge_values_match_cpython_in_the_kernel(fn, mode):
    frame = pl.DataFrame({"n": [0, 1, -1, 2, -2, 5, 2], "k": [0, 10 ** 12, 10 ** 12 + 1, 62, 63, 0, 1]})
    assert run_mode(mode, fn, frame, strict_compile=True) == [1, 1, -1, 2 ** 62, -2 ** 63, 1, 2]


@pytest.mark.parametrize("mode", COMPILED)
@pytest.mark.parametrize("fn,n,k", [(over_power, 3, 40), (power, 3, 40), (power, 2, 63), (power, -2, 64), (power, 10 ** 10, 2),
                                    (builtin_power, 10, 20), (builtin_power, 2, 63)])
def test_an_int_power_beyond_int64_raises_in_the_kernel(mode, fn, n, k):
    with pytest.raises(OverflowError):
        run_mode(mode, fn, pl.DataFrame({"n": [n], "k": [k]}))


@pytest.mark.parametrize("mode", COMPILED)
@pytest.mark.parametrize("fn", [inverse, power, builtin_inverse, builtin_power])
def test_an_int_to_a_negative_int_power_raises_in_the_kernel(fn, mode):
    with pytest.raises(ValueError, match="no int result"):
        run_mode(mode, fn, pl.DataFrame({"n": [2], "k": [-1]}))


def test_an_int_to_a_negative_int_power_is_a_float_when_interpreted():
    frame = pl.DataFrame({"n": [2, -7, 5], "k": [-1, -1, -2]})
    # CPython semantics: the kernels refuse instead, since an int power cannot also be a float.
    assert run_mode("interpreted", float_result_power, frame) == [0.5, -7 ** -1, 0.04]


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("fn", [inverse, power, builtin_inverse, builtin_power])
def test_zero_to_a_negative_int_power_raises_in_every_mode(fn, mode):
    with pytest.raises(ZeroDivisionError):
        run_mode(mode, fn, pl.DataFrame({"n": [0], "k": [-1]}))


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("fn", [builtin_float_power, math_float_power])
@pytest.mark.parametrize("x", [0.0, -0.0])
def test_pow_of_a_zero_float_to_a_negative_int_raises_in_every_mode(x, fn, mode):
    with pytest.raises((ZeroDivisionError, ValueError)):   # CPython's math.pow raises ValueError
        run_mode(mode, fn, pl.DataFrame({"x": [x], "k": [-2]}))


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("mode", ALL_MODES)
def test_pow_with_a_modulus_answers_as_python_in_every_mode(mode):
    frame = pl.DataFrame({"n": [3, 3], "k": [500, -1]})
    assert run_mode(mode, builtin_power_modulo, frame) == [pow(3, 500, 97), pow(3, -1, 97)]


def test_a_float_to_an_int_power_keeps_the_float_result_in_every_mode():
    frame = pl.DataFrame({"x": [2.0, 0.5, -1.5], "k": [-2, 3, 5]})
    want = [x ** k for x, k in zip(frame["x"], frame["k"])]
    for mode in ALL_MODES:
        assert run_mode(mode, float_power, frame) == want, mode


def log_of(x: float) -> float:
    return math.log(x)


def root_of(x: float) -> float:
    return math.sqrt(x)


def exp_of(x: float) -> float:
    return math.exp(x)


def float_to_float(x: float, y: float) -> float:
    return x ** y


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
@pytest.mark.parametrize("fn,record,kernel,error", [
    (log_of, {"x": 0.0}, -math.inf, ValueError),
    (root_of, {"x": -1.0}, math.nan, ValueError),
    (exp_of, {"x": 1000.0}, math.inf, OverflowError),
    (float_power, {"x": 0.0, "k": -2}, math.inf, ZeroDivisionError),
    (float_to_float, {"x": 1e200, "y": 2.0}, math.inf, OverflowError),
])
def test_float_math_python_refuses_is_nan_or_inf_in_a_kernel(engine, fn, record, kernel, error):
    # Interpreted mode is CPython; a kernel keeps libm's answer.
    exe = flow(fn, name="p").compile(engine)
    if engine == "interpreted":
        with pytest.raises(error):
            exe.run(record)
    else:
        got = exe.run(record)[fn.__name__]
        assert got == kernel or math.isnan(got) and math.isnan(kernel)


def over_limit(n: int, limit: float) -> bool:
    return n > limit


def third(n: int) -> float:
    return n / 3


def to_tens(m: int) -> int:
    return round(m, -1)


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
def test_an_int_past_2_to_53_meets_a_float_as_a_float64_in_a_kernel(engine):
    frame = pl.DataFrame({"n": [2 ** 53 + 1], "limit": [float(2 ** 53)], "m": [2 ** 62]})
    exe = flow(over_limit, third, to_tens, name="p").compile(engine)
    out = (exe.run(frame.lazy()).collect() if engine == "polars" else exe.run(frame)).row(0, named=True)
    exact = (True, 3002399751580331.0, 4611686018427387900)
    rounded = (False, 3002399751580330.5, 2 ** 62)
    assert (out["over_limit"], out["third"], out["to_tens"]) == (exact if engine == "interpreted" else rounded)
