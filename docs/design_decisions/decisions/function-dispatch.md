# Function dispatch: `decikit_function`

Read this before changing `decikit/_utils/function_dispatch.py` or adding a function to `decikit/analytics` that takes a scalar, a Polars expression or a series.

## Typed functions are `typing.overload`s under a private name, assigned to the public one

- A typed function writes each overload once, as a `typing.overload` with its body, under a private name (`_credit_score`), then an implementation holding the docstring, then `credit_score = decikit_function(_credit_score, name="credit_score")`. `decikit_function` dispatches over `typing.get_overloads`; `Dispatcher[F]` declares `__call__: F` for checkers, so they see the overloads and `bind`, and editors show the docstring.
- Why a private name: pyright and mypy type a name defined by `def` as that function in every other module, whatever is assigned to it later, so `credit_score = decikit_function(credit_score)` loses `bind` outside its own module. `name=` gives back the public name for pickling, the step name and the output column.
- Not: a hand-written `Protocol` per function (every signature written twice) or `@decikit_function` on the overload implementation (checkers ignore that decorator).
- `bind` makes a step of the first overload, which is the scalar one the engine compiles.

## `bind` is the step's own classmethod, named in the decorator

- `fn.bind(...)` calls the `bind` classmethod of a `Bindable` step: `FunctionStep.bind` by default, or the one named with `@decikit_function(bind=PointsStep.bind)`. The step defines `bind(cls, function, /, ...)` with its own parameters, so one function binds to a `FunctionStep`, a `BoundFunction` or a `PointsStep` without the decorator knowing their fields. `fn.bind` takes the step's name as its one positional-only argument, which is why a keyword never clashes with a function argument called `name`. `nogil` and `suppress_checks` belong to the function, so they sit on the decorator as `compile=CompileProperties(...)`, overridden per step with `dataclasses.replace(step, nogil=...)`. Where an argument reads from or a step writes to is wiring: `input("col", missing=...)` on the argument, `step.output` to refer to what another step writes, `relabel` to rename.
- The fields every step has (`name`, `id`, `suppress_checks`, `reads`, `writes`) are keyword arguments of `Dispatcher.bind`, set on whatever the step's `bind` returns, so no step's `bind` repeats them.
- Typing: `Dispatcher[F, T]` takes `T` from the method, so `points.bind(...)` is a `PointsStep`; the step's own arguments are `Any`. A `ParamSpec` would carry them over, and with the name positional-only nothing sits beside `P.kwargs`. A `.pyi` stub types a function's own `bind` arguments when it matters.
- Why `Dispatcher` is not the step: it is one mutable object per function (the overloads, a lock); a step is a frozen value per placement, and an unbound `fn` must not pass as a step.
- `FunctionStep.with_defaults(...)` is the copy with new param defaults; it was `FunctionStep.bind` before `bind` became the classmethod.
- Not: a `Dispatcher` subclass per step type (a second class beside every step) or decorator options listing step fields (every step's fields again).
- See: `decikit/analytics/scoring/_credit_score.py`, `tests/test_decorator.py`
