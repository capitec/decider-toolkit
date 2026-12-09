import copy
import pickle

import pytest

from decikit.exceptions import DecikitMissingDependencyError, MissingInputError, ParamsError

ERRORS = [
    MissingInputError("income", "p/step", 3, 10),
    MissingInputError("income", "", 0, 10, absent=True, fix="Add it."),
    DecikitMissingDependencyError("sanic", "serve-sanic"),
    ParamsError("bad"),
]


@pytest.mark.parametrize("roundtrip", [lambda e: pickle.loads(pickle.dumps(e)), copy.copy, copy.deepcopy])
@pytest.mark.parametrize("error", ERRORS, ids=lambda e: type(e).__name__)
def test_errors_survive_pickle_and_copy(error, roundtrip):
    back = roundtrip(error)
    assert type(back) is type(error)
    assert str(back) == str(error)
    assert back.__dict__ == error.__dict__
