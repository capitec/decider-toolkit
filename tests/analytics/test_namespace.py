import importlib
import pkgutil

import pytest

import decikit.analytics as analytics
from decikit._utils.function_dispatch import Dispatcher

PACKAGES = [m.name for m in pkgutil.iter_modules(analytics.__path__) if not m.name.startswith("_")]


@pytest.mark.parametrize("name", PACKAGES)
def test_every_function_of_a_submodule_is_importable_from_analytics(name):
    package = importlib.import_module(f"decikit.analytics.{name}")

    missing = [f for f in package.__all__ if isinstance(getattr(package, f), Dispatcher)
               and (f not in analytics.__all__ or getattr(analytics, f) is not getattr(package, f))]

    assert not missing
