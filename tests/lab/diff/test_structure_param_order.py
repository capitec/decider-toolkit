from decikit.lab import diff
from decikit.pipeline import flow, param, step


def _flow(s: float):
    @step(output="y")
    def f(x: float, a: float = param(s), b: float = param(s + 1), c: float = param(s + 2),
          d: float = param(s + 3), e: float = param(s + 4), g: float = param(s + 5),
          h: float = param(s + 6), i: float = param(s + 7)) -> float:
        return x

    return flow(f, name="p")


def test_param_changes_follow_declaration_order():
    names = [p.name for p in diff.structure(_flow(0.0), _flow(100.0)).params]
    assert names == ["a", "b", "c", "d", "e", "g", "h", "i"]
