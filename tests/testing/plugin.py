"""Collects every registered test of a `TestCase` as its own pytest test; `tests/conftest.py` loads it."""
from __future__ import annotations

from typing import Any

import pytest

from tests.testing.cases import TestCase


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makeitem(collector: Any, name: str, obj: Any) -> list[pytest.Function] | None:
    if not isinstance(obj, TestCase):
        return None
    items = []
    for case in obj.cases:
        item = pytest.Function.from_parent(collector, name=f"{name}[{case.name}]", callobj=_runner(obj, case),
                                           originalname=name)
        item.user_properties.append(("description", case.description))
        items.append(item)
    return items


def _runner(testcase: TestCase, case: Any) -> Any:
    # Its signature asks pytest for the `subtests` fixture: one subtest per signature a dict runs.
    def run(subtests: pytest.Subtests) -> None:
        testcase.run_test(case, subtests)

    return run
