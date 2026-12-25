from decikit.lab import diff
from decikit.pipeline import flow, param, step


@step
def capped(amount: float, cap: float = param(100.0)) -> float:
    return min(amount, cap)


def _flow(cap):
    gold = capped.with_defaults(cap=cap)

    def limit(income: float) -> float:
        return gold(income * 3.0)

    return flow(limit, name="p")


def test_a_value_bound_to_a_step_another_step_calls_is_a_change():
    assert diff.structure(_flow(500.0), _flow(500.0)).identical
    changed = diff.structure(_flow(500.0), _flow(900.0))
    assert not changed.identical and [c.ref.path for c in changed.changed_steps] == ["p/limit"]
