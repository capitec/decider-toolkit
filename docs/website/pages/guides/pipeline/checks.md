---
icon: lucide/shield-check
---

# Checks

Checks read a pipeline and report what is risky about it before it ships: a division by an input that may be zero, an int product that can pass int64 and wrap, a step that reads the clock, a param without bounds. Each finding has a stable code (`DCD104`), names the step, points at the file and line, and says in one line what to do instead.

The toolkit only reports. Whether a warning blocks a release is your policy.

## Example

```python
from decikit.pipeline import flow, param, step
from decikit.types import Currency
from decikit.lab import checks


def ratio(income: float, debt: float) -> float:
    return debt / income


def approved(ratio: float, limit: float = param(0.4)) -> bool:
    return ratio <= limit


@step(output="fee", suppress_checks=["float_money"])
def fee(amount: float, rate: float = param(0.0175)) -> Currency:
    return round(amount * rate, 2)


pipeline = flow(ratio, approved, fee, name="loan")
report = checks.run(pipeline, [c for c in checks.standard if c != "durable_ids"])
print(report.to_text())
print(report.ok, report.fail_on("warning"))
```

```text
pipeline.py:16: warning DCD102 float_money: loan/fee: returns float round(amount * rate, 2) into a Decimal output (suppressed by float_money on loan/fee)
    fix: return a Decimal: multiply a Decimal by the float, or build one with Currency(major, minor)
pipeline.py:7: warning DCD104 division_by_variable: loan/ratio: debt / income divides by income, which may be zero
    fix: guard it (`if b != 0`), use max(b, eps), or bound the param with gt=0
pipeline.py:11: info DCD108 nan_propagation: loan/approved: ratio is compared without a NaN guard; a NaN takes the false side silently
    fix: check math.isnan, or fill the null upstream
info DCD301 param_unconstrained: param 'limit' of loan/approved has no bounds
    fix: add `ge=`/`le=` so a bad params document is refused
info DCD301 param_unconstrained: param 'rate' of loan/fee has no bounds
    fix: add `ge=`/`le=` so a bad params document is refused
loan: 3 info, 1 warning, 0 error, 1 suppressed
True True
```

## How it works

1. `checks.run(pipeline)` runs the standard set and returns a `Report`. With no list it uses the project's `checks.yaml` if there is one.
2. Each `Finding` has a `code`, a `severity` (`info`, `warning`, `error`), the `step`, a `file` and `line`, and a `fix`.
3. `report.ok` is true when no unsuppressed finding is an error. `report.fail_on("warning")` is true when any unsuppressed finding is at least a warning.
4. `suppress_checks` on `fee` silenced `float_money` and the finding stayed in the report, marked. It takes aliases or codes, on `@step` and on every composite, and a suppression on a flow covers the steps inside it.
5. `report.to_text()`, `report.model_dump_json()` and `report.to_sarif()` give text, JSON and SARIF for code scanning.

## The check families

The third digit of a code is its family. `decikit check --list` prints every check, and `checks.standard` is the set that needs neither data nor execution.

| Codes | Family | Finds, for example |
|---|---|---|
| `DCD0xx` | Determinism | clock or random reads, shared state, in-place mutation |
| `DCD1xx` | Numeric | int64 overflow, float money, division by a variable, NaN, float equality |
| `DCD2xx` | Structure | unreachable branches, dead outputs, shadowed writes, unbounded loops |
| `DCD3xx` | Params | no bounds, default out of bounds, unused params, an invalid params document |
| `DCD4xx` | Ids | missing or duplicate durable ids, unknown suppression names |
| `DCD5xx` | Runtime (opt-in) | `crash_probe`, `mode_divergence`, NaN output, missing required inputs |

Name a runtime check yourself, and pass data for those that need it: `checks.run(pipeline, ["crash_probe", "missing_required"], data=frame)`. A check that needs data and got none appears in `report.skipped`.

## Selecting and gating

The second argument of `checks.run` picks what runs: aliases, config dicts such as `{"type": "durable_ids", "severity": "error"}`, or `checks.standard`. Sets nest, so `[checks.standard, "crash_probe"]` adds one check. For a whole project, put the policy in `checks.yaml`:

```yaml
extends: standard
checks:
  - {type: durable_ids, severity: error}
disable: [nan_propagation]
fail_on: error
```

On the command line, `decikit check loanchk.pipeline:build` prints the report and exits 1 when the gate fails. `--select DCD1` keeps one family, `--fail-on warning` tightens the gate, `--data` enables data checks, and `--format sarif` writes SARIF for GitHub code scanning.

## Finding a step that compiles to another answer

numba [computes a few things differently](compile-and-fallback.md#what-a-kernel-answers-differently) from Python. The `mode_divergence` check looks for them in your own steps. It runs each compiled step in Python and in a kernel on 200 made-up records, whose values come from the input types and from the numbers and texts in the step and its params, and reports the first record whose answers visibly differ:

```python
def adverse_count(arrears: int, judgments: int) -> int:
    return (not not arrears) + (not not judgments)      # a kernel gives the number itself, not True


print(checks.run(flow(adverse_count, name="loan"), ["mode_divergence"]).to_text())
```

```text
pipeline.py:1: error DCD505 mode_divergence: loan/adverse_count: the compiled step gives {'adverse_count': 10} where Python gives {'adverse_count': 2}, for {'arrears': 5, 'judgments': 5}
    fix: rewrite the expression that differs; the known ones are listed under 'What a kernel answers differently' in the compiled modes guide
loan: 0 info, 0 warning, 1 error
```

It is not in the standard set, because it runs your steps and compiles them. Turn it on for a project in `checks.yaml`:

```yaml
extends: standard
checks:
  - {type: mode_divergence}
```

- Only steps numba compiles are run. A step that runs in Python has Python's answer already. Compiled code cannot read a file or call a service, with one exception: a step that uses numba's `objmode` runs that Python code up to 400 times, on made-up values. Leave the check out for a pipeline with such a step.
- Params keep their defaults. To test your own values, pass the document: `checks.run(pipeline, ["mode_divergence"], params=doc)`.
- It does not report a difference in the last digits of a float.
- It tries a sample of values. A report with no finding is good evidence, not a proof.
- A step it cannot test, such as one with a required param you passed no value for, is listed as `skipped` with the reason.
- A step that draws random numbers is reported too, because no two runs of it agree. Pass the number in as an input.

To compare whole engines on your own data, use [`assert_equivalent`](debugging-and-testing.md#testing-a-flow).

## Writing your own

A check is a `Check` subclass, or a function decorated with `@checks.check(code="ACME002", severity="info")`, that yields findings built with `ctx.finding(node, message, fix=...)`. Use your own code prefix, never `DCD`. [Extending the toolkit](extending.md) covers the full interface, registries and entry points.

!!! warning "A crashing run silences the data checks"
    `nan_output` and `constant_output` run the flow once over your data. If that run raises, they report nothing. Pair them with `crash_probe`.

## Next

- [Extending the toolkit](extending.md) shows how to register your own checks.
- [Decision tracing](tracing.md) uses durable ids, which the `durable_ids` check enforces.
- [Lab: checks](../../architecture/lab/checks.md) covers the report model, the context a check receives and SARIF.
