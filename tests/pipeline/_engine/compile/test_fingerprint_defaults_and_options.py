"""A walked function's default arguments and a jitted helper's numba options are part of its key."""
from numba import njit, types

from decikit.pipeline import missing_as, param
from decikit.pipeline._engine.compile import fingerprint


def helper(scale):
    def run(x, scale=scale, *, offset=0.0):
        return x * scale + offset

    return run


def step_calling(helper):
    def run(x: float) -> float:
        return helper(x)

    return run


def test_a_default_argument_of_a_called_function_changes_the_key():
    assert fingerprint(step_calling(helper(2.0))) == fingerprint(step_calling(helper(2.0)))
    assert fingerprint(step_calling(helper(2.0))) != fingerprint(step_calling(helper(3.0)))


def test_a_keyword_default_of_a_called_function_changes_the_key():
    def with_offset(offset):
        def run(x, *, offset=offset):
            return x + offset

        return run

    assert fingerprint(step_calling(with_offset(1.0))) != fingerprint(step_calling(with_offset(2.0)))


def test_a_jitted_helper_default_changes_the_key_of_the_step_calling_it():
    assert fingerprint(step_calling(njit(helper(2.0)))) != fingerprint(step_calling(njit(helper(3.0))))


def test_numba_options_of_a_called_dispatcher_change_the_key():
    def divide(x, y):
        return x / y

    numpy_model = step_calling(njit(error_model="numpy")(divide))
    python_model = step_calling(njit(error_model="python")(divide))
    assert fingerprint(numpy_model) != fingerprint(python_model)
    assert fingerprint(numpy_model) == fingerprint(step_calling(njit(error_model="numpy")(divide)))


def test_explicit_signatures_and_locals_of_a_called_dispatcher_change_the_key():
    def half(x):
        y = x / 2
        return y

    def key(dispatcher):
        return fingerprint(step_calling(dispatcher))

    assert key(njit("int64(int64)")(half)) != key(njit("float64(float64)")(half))
    assert key(njit(locals={"y": types.int64})(half)) != key(njit(locals={"y": types.float64})(half))
    lazy = njit(half)
    before = key(lazy)
    lazy(1.0)
    assert key(lazy) == before


def test_a_param_or_missing_as_default_of_a_called_function_is_keyed_by_its_value():
    def marked(flag):
        def run(x, twice=param(flag), keep=missing_as(flag)):
            return x * 2 if twice and keep else x

        return run

    assert fingerprint(step_calling(marked(True)), strict=True) == fingerprint(step_calling(marked(True)))
    assert fingerprint(step_calling(marked(True))) != fingerprint(step_calling(marked(False)))
