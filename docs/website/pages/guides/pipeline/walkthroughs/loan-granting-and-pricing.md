---
icon: lucide/landmark
---

# Tutorial: loan granting and pricing

You will build a small unsecured loan service from an empty folder. An applicant asks for an amount over a term; the service checks eligibility, scores a points scorecard, maps the score to a risk grade, prices the loan from a rate card and tests affordability.

You write the steps as Python, keep the scorecard and rate card in config documents, run the service over a frame and over HTTP, then change the policy with a new config version and no code change. The full example is `examples/loan-granting-pricing`.

## 1. Create the project

```bash
$ decikit template flex_loan
created flex_loan/README.md
created flex_loan/__init__.py
created flex_loan/configs/0.0.0/params.json
created flex_loan/conftest.py
created flex_loan/.env
created flex_loan/inference.py
created flex_loan/pipeline.py
created flex_loan/sample_request.json
created flex_loan/tests/test_pipeline.py
```

The template is a working credit project. You replace its pipeline, configs and sample request below; the other files stay. [Projects and serving](../projects-and-serving.md) explains each one.

## 2. Write the steps

Replace `flex_loan/pipeline.py`. Each function's arguments are what it reads and its name is what it writes; `param()` marks policy numbers, and `risk_grade` loops over a [parameter table](../parameter-tables.md) of cut-offs. `build` receives the two config documents already loaded.

```python
"""Flex Loan granting and pricing: eligibility, an application scorecard, a risk grade,
a rate card, the instalment and an affordability test."""
from decikit.pipeline import ParamTable, flow, param, param_table


def eligible(age: float, monthly_income: float,
             min_age: float = param(18.0), min_income: float = param(3000.0)) -> bool:
    return age >= min_age and monthly_income >= min_income


def risk_grade(app_score: float,
               bands: ParamTable = param_table({"min_score": float, "grade": int},
                                               default=[{"min_score": 0.0, "grade": 4},
                                                        {"min_score": 600.0, "grade": 3},
                                                        {"min_score": 650.0, "grade": 2},
                                                        {"min_score": 700.0, "grade": 1}])) -> int:
    grade = 5
    for i in range(len(bands.min_score)):
        if app_score >= bands.min_score[i]:
            grade = bands.grade[i]
    return grade


def instalment(amount: float, term_months: float, annual_rate: float) -> float:
    r = annual_rate / 12.0
    if r == 0.0:
        return round(amount / term_months, 2)
    return round(amount * r / (1.0 - (1.0 + r) ** -term_months), 2)


def affordable(instalment: float, monthly_income: float, monthly_expenses: float,
               max_share: float = param(0.35, ge=0.0, le=1.0)) -> bool:
    return instalment <= (monthly_income - monthly_expenses) * max_share


def approved(eligible: bool, affordable: bool, risk_grade: int, worst_grade: int = param(4)) -> bool:
    return eligible and affordable and risk_grade <= worst_grade


def build(application_card, rate_card):
    return flow(eligible, application_card, risk_grade, rate_card, instalment, affordable, approved,
                name="flex_loan").emit("app_score", "risk_grade", "annual_rate", "instalment", "eligible", "affordable")
```

## 3. Write the config documents

Put the scorecard in `flex_loan/configs/0.0.0/application_card.json`. Each variable is binned, and the points add to `app_score`:

```json
{"type": "scorecard", "name": "application_card", "output_name": "app_score",
 "variables": [
   {"type": "constant", "score": 600, "output_name": "base_points"},
   {"type": "scored", "variable_name": "age", "default": {"value": 0},
    "bins": [{"value": -20, "upper_bound": 25}, {"value": 10, "lower_bound": 25, "upper_bound": 55},
             {"value": 20, "lower_bound": 55}]},
   {"type": "scored", "variable_name": "months_employed", "default": {"value": -15},
    "bins": [{"value": -10, "upper_bound": 12}, {"value": 15, "lower_bound": 12, "upper_bound": 60},
             {"value": 40, "lower_bound": 60}]},
   {"type": "scored", "variable_name": "utilisation", "default": {"value": 0},
    "bins": [{"value": 50, "upper_bound": 0.3}, {"value": 10, "lower_bound": 0.3, "upper_bound": 0.8},
             {"value": -40, "lower_bound": 0.8}]}
 ]}
```

Put the rate card in `rate_card.json` beside it. The first row an application matches sets `annual_rate`:

```json
{"type": "decision_table", "name": "rate_card",
 "columns": {"grade": "Int64", "amt_lo": "Float64", "amt_hi": "Float64", "annual_rate": "Float64"},
 "rows": [
   {"grade": 1, "amt_lo": null, "amt_hi": 50000, "annual_rate": 0.135},
   {"grade": 1, "amt_lo": 50000, "amt_hi": null, "annual_rate": 0.115},
   {"grade": 2, "amt_lo": null, "amt_hi": 50000, "annual_rate": 0.175},
   {"grade": 2, "amt_lo": 50000, "amt_hi": null, "annual_rate": 0.155},
   {"grade": 3, "amt_lo": null, "amt_hi": 50000, "annual_rate": 0.215},
   {"grade": 3, "amt_lo": 50000, "amt_hi": null, "annual_rate": 0.195},
   {"grade": 4, "amt_lo": 0, "amt_hi": null, "annual_rate": 0.255}
 ],
 "expression": {"type": "and", "expressions": [
   {"type": "eq", "variable": "risk_grade", "value_column": "grade"},
   {"type": "between", "variable": "amount", "lower_bound_column": "amt_lo", "upper_bound_column": "amt_hi"}]},
 "outputs": ["annual_rate"], "default": [0.275]}
```

`params.json` holds each param under its step. `build(...).parameters().defaults()` prints the shape, and `sample_request.json` holds one request (`{"age": 34, "monthly_income": 28000, ...}`) that `decikit build` uses to warm the kernels. [Trees, tables and scorecards](../trees-tables-scorecards.md) covers the document types.

## 4. Run a frame of applicants

Load the latest config, build the pipeline and run three applicants through it.

```python
import polars as pl
from decikit.pipeline import ConfigurableStep
from decikit.pipeline.config import JsonFileStore
from flex_loan.pipeline import build

store = JsonFileStore(basepath="flex_loan/configs")
config = store.read("0.0.0").config
pipeline = build(ConfigurableStep.load(config["application_card"]), ConfigurableStep.load(config["rate_card"]))

applicants = pl.DataFrame({
    "age": [34.0, 23.0, 61.0], "monthly_income": [28000.0, 9000.0, 41000.0],
    "monthly_expenses": [14000.0, 6500.0, 12000.0], "months_employed": [40.0, 6.0, 120.0],
    "utilisation": [0.25, 0.92, 0.10], "amount": [60000.0, 30000.0, 150000.0], "term_months": [36.0, 24.0, 60.0],
})
out = pipeline.run(applicants, params=config["params"])
print(out.select("app_score", "risk_grade", "annual_rate", "instalment", "approved"))
```

```text
shape: (3, 5)
┌───────────┬────────────┬─────────────┬────────────┬──────────┐
│ app_score ┆ risk_grade ┆ annual_rate ┆ instalment ┆ approved │
│ ---       ┆ ---        ┆ ---         ┆ ---        ┆ ---      │
│ f64       ┆ i64        ┆ f64         ┆ f64        ┆ bool     │
╞═══════════╪════════════╪═════════════╪════════════╪══════════╡
│ 675.0     ┆ 2          ┆ 0.155       ┆ 2094.64    ┆ true     │
│ 530.0     ┆ 4          ┆ 0.255       ┆ 1608.68    ┆ false    │
│ 710.0     ┆ 1          ┆ 0.115       ┆ 3298.89    ┆ true     │
└───────────┴────────────┴─────────────┴────────────┴──────────┘
```

The first applicant scores 600 + 10 (age) + 15 (employment) + 50 (utilisation) = 675, grade 2. The second is declined: the R1 608.68 instalment is more than 35% of the R2 500 left after expenses. For one decision at a time, `pipeline.compile("fused").run(record, params)` takes a dict and is the fast path.

## 5. Build and serve

`decikit build` loads the latest config version, validates its params and warms the compiled kernels with the sample request. Then `decikit serve` answers over HTTP.

```bash
$ decikit build
built config version 0.0.0 (pipeline flex_loan.pipeline:build, engine fused)
$ decikit serve --workers 1 --port 39109 --host 127.0.0.1 &
$ curl -s -d @sample_request.json -H 'content-type: application/json' localhost:39109/invocations
{"age":34,"monthly_income":28000,"monthly_expenses":14000,"months_employed":40,"utilisation":0.25,"amount":60000,"term_months":36,"approved":true,"base_points":600.0,"age_score":10.0,"months_employed_score":15.0,"utilisation_score":50.0,"app_score":675.0,"risk_grade":2,"annual_rate":0.155,"instalment":2094.64,"eligible":true,"affordable":true}
```

The response holds the request plus every output, with each variable's points as reason codes. A JSON array, CSV or Parquet body runs as a frame instead.

## 6. Retune with a new config version

Policy tightens: grade cut-offs move up and instalments may take 30% of disposable income instead of 35%. Both are params, so copy the latest version, edit the copy and create a new version.

```python
import copy
from decikit.pipeline.config import JsonFileStore

store = JsonFileStore(basepath="configs")
current = store.read(store.latest_version())
config = copy.deepcopy(current.config)
config["params"]["flex_loan"]["risk_grade"]["bands"] = [
    {"min_score": 0.0, "grade": 4},
    {"min_score": 610.0, "grade": 3},
    {"min_score": 680.0, "grade": 2},
    {"min_score": 720.0, "grade": 1},
]
config["params"]["flex_loan"]["affordable"]["max_share"] = 0.30
new = store.create_version(config)
print(current.version, "->", new.version)
print(sorted(store.versions()))
```

```text
0.0.0 -> 0.1.0
[Version(major=0, minor=0, patch=0), Version(major=0, minor=1, patch=0)]
```

Build and restart the server, which stages the latest version on start. The same applicant, still scoring 675, is now grade 3 and priced at 19.5%:

```bash
$ decikit build
built config version 0.1.0 (pipeline flex_loan.pipeline:build, engine fused)
$ decikit serve --workers 1 --port 39109 --host 127.0.0.1 &
$ curl -s -d @sample_request.json -H 'content-type: application/json' localhost:39109/invocations
{"age":34,"monthly_income":28000,"monthly_expenses":14000,"months_employed":40,"utilisation":0.25,"amount":60000,"term_months":36,"approved":true,"base_points":600.0,"age_score":10.0,"months_employed_score":15.0,"utilisation_score":50.0,"app_score":675.0,"risk_grade":3,"annual_rate":0.195,"instalment":2214.56,"eligible":true,"affordable":true}
```

A version that fails param validation (for example `max_share` of 1.5, outside `ge=0.0, le=1.0`) never goes live: `decikit build` raises a `ParamsError`.

## Next

- [Projects and serving](../projects-and-serving.md): versions, handlers, staging and rollback.
- [Trees, tables and scorecards](../trees-tables-scorecards.md): scorecards and decision tables in depth.
- [Comparing versions](../diff-and-equivalence.md): see what a new version changes before it ships.
- [Compare two policy versions](compare-two-policy-versions.md): the next tutorial.
