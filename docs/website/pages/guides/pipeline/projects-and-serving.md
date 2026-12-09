---
icon: lucide/server
---

# Projects and serving

A pipeline in a notebook becomes a service in three commands. `decikit template` writes a project, `decikit build` checks a config version and warms its kernels, and `decikit serve` answers `POST /invocations` over HTTP. The code lives in the project's Python package. Params and tree, table and scorecard documents live in versioned config folders, so a policy change ships as a new config version, not a code release.

## Example

```bash
$ decikit template credit_risk
created credit_risk/README.md
created credit_risk/__init__.py
created credit_risk/configs/0.0.0/params.json
created credit_risk/conftest.py
created credit_risk/.env
created credit_risk/inference.py
created credit_risk/pipeline.py
created credit_risk/sample_request.json
created credit_risk/tests/test_pipeline.py

$ cd credit_risk && decikit build
decikit: pipeline credit_risk.pipeline:build from /…/credit_risk/pipeline.py
decikit: handler credit_risk.inference:Handler from /…/credit_risk/inference.py
built config version 0.0.0 (pipeline credit_risk.pipeline:build, engine fused)

$ decikit serve --workers 1 --port 8080
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8080 (Press CTRL+C to quit)
```

In a second terminal:

```bash
$ curl -s -d @sample_request.json -H 'content-type: application/json' localhost:8080/invocations
{"income":1000.0,"debt":250.0,"applied_on":"2026-01-15","approved":true}
```

## How it works

1. `pipeline.py` holds your steps and a `build()` function that returns the pipeline. The template's version scores `debt_ratio`, `month_end` and `approved`.
2. `.env` points the toolkit at it: `DECIKIT_API__PIPELINE=credit_risk.pipeline:build`, `DECIKIT_API__HANDLER=credit_risk.inference:Handler` and `DECIKIT_CONFIG__BASEPATH=configs`. Settings are `DECIKIT_*` environment variables, with `__` between nested names.
3. `configs/0.0.0/params.json` is the first config version: `{"credit_risk": {"approved": {"limit": 0.4, "month_end_limit": 0.3}}}`.
4. `decikit build` does what a server worker does at startup, then stops. It imports the pipeline, validates the params and scores `sample_request.json` through every kernel, which fills numba's disk cache. Run it in CI and on the image the server runs on.
5. `decikit serve` stages and activates the latest version in each worker before `GET /ping` answers 200. Until then both routes answer 503.

The template's tests pass straight away (`pytest -q` in the project). They show one `FallbackWarning`, because `month_end` reads a `date`, which no kernel holds. See [compile and fallback](compile-and-fallback.md).

## Project layout

By default the project directory is the package: `pipeline.py`, `inference.py`, `.env`, `configs/` and `tests/` sit side by side, and `import credit_risk` resolves to the directory. Run `decikit build` and `decikit serve` from it.

If you prefer the `src/` layout that `uv init --package` makes, add `--src`:

```bash
$ decikit template credit_risk --src
created credit_risk/.env
created credit_risk/README.md
created credit_risk/configs/0.0.0/params.json
created credit_risk/pyproject.toml
created credit_risk/sample_request.json
created credit_risk/src/credit_risk/__init__.py
created credit_risk/src/credit_risk/inference.py
created credit_risk/src/credit_risk/pipeline.py
created credit_risk/tests/test_pipeline.py
```

Only the package moves to `src/credit_risk/`. `.env`, `configs/`, `sample_request.json` and `tests/` stay in the project root, and you run every command from there. `pyproject.toml` makes the package installable (`uv sync`) and puts `src/` on pytest's path. `decikit build` and `decikit serve` also put `./src` on the import path, so they work before the package is installed. Settings are the same in both layouts: `DECIKIT_API__PIPELINE=credit_risk.pipeline:build`.

## Request and response

A JSON object is one record and takes the fast single-record path. Anything else is a frame. `content-type` (case and parameters such as `; charset=utf-8` are ignored; the charset must be UTF-8) can be `application/json` (object or array), `application/jsonl`, `text/csv`, `application/x-parquet` or Arrow. `accept` (a list with `q` values and `*/*` wildcards is understood) picks JSON, JSONL, CSV, Parquet or Arrow IPC for the response, which holds the input columns plus every pipeline output.

A `date` or `datetime` input arrives as an ISO string, in a record or in an array alike (`"2026-01-31"`, `"2026-01-31T10:00:00"`); anything else is a 400 naming the input. A time zone reaches the step as a single record gives it: `"2026-01-15T10:00:00+02:00"` is `ts.hour == 10` with a `+02:00` offset, a `Z` timestamp is UTC, and an array may hold different offsets, each row its own. The exception is a pipeline with a frame step: a record already goes through a polars frame there, which turns every offset into UTC, so the array does too. A step that needs one zone converts it itself, for example `ts.astimezone(ZoneInfo("Africa/Johannesburg"))`. A timestamp without an offset stays naive (nothing is assumed), a `date` input refuses a timestamp, and one column mixing zone-aware and naive timestamps is a 400. In a pipeline of row steps a zone-aware timestamp is echoed as ISO text in every response format; beside a frame step it is a UTC `Datetime`, as a record's is.

Errors raised by the toolkit come back as `{"message": ...}` with their status. A missing input is a 400:

```bash
$ curl -s -d '{"debt":350,"applied_on":"2026-01-15"}' -H 'content-type: application/json' localhost:8080/invocations
{"message": "input 'income' of step 'credit_risk/debt_ratio' is required but column 'income' is not in the input frame or record. Fix the data, or declare `income: T = missing_as(fill)` or `income: T | None`."}
```

An unsupported `content-type` is a 415 and an unsupported `accept` a 406. Other exceptions, such as a `ZeroDivisionError` in a step, come back as a plain 500, so guard divisions in the step.

To change request handling, override a hook in the project's `inference.py` `Handler`: `input_fn`, `output_fn`, `process_fn`, `warm_fn`, `pipeline_fn`, `init_fn` or `shutdown_fn`.

## Retune with a new config version

A version is a folder, `configs/<major.minor.patch>/<key>.json`, and it is never edited after it is written. To change the policy, add a folder and rebuild:

```bash
$ mkdir configs/0.1.0
$ echo '{"credit_risk": {"approved": {"limit": 0.3, "month_end_limit": 0.2}}}' > configs/0.1.0/params.json
$ decikit build
built config version 0.1.0 (pipeline credit_risk.pipeline:build, engine fused)
```

Restart `decikit serve` and it serves 0.1.0. A request with `debt: 350` on `income: 1000` is now declined (ratio 0.35 against a limit of 0.3). In Python, `JsonFileStore(...).create_version({"params": ...})` writes the next version for you. Params are validated when a version is staged, so a bad value such as `limit: 1.5` fails `decikit build`, not a request.

A running server stages the latest version once, at startup. `RequestHandler.stage()`, `activate()` and `rollback()` swap versions in your own code. To replay an old decision, run it against the version that made it.

??? note "Documents, containers and reuse"
    Each argument of `build` names a key of the config version, so `def build(risk)` receives `configs/<version>/risk.json` already loaded. A version with a changed tree builds a new pipeline.
    `docker/Dockerfile` builds a serving image. Run `decikit build` while the image is built so a bad config fails the build, not the first request.
    To reuse another project, import its package and put its pipeline in yours: `flow(build_core().relabel(reads={"debt": "total_debt"}), offer)`.

## Common mistakes

!!! warning "Serving a different CPU than you built on"
    `decikit build` records the CPU it built for. If `decikit serve` starts on another, it warns and every worker compiles at startup.

!!! warning "Sending one record as an array"
    A one-element array goes down the frame path and comes back as an object. Send a single JSON object for one decision.

## Next

- [Compile and fallback](compile-and-fallback.md) for what the first request costs.
- [Loan granting and pricing](walkthroughs/loan-granting-and-pricing.md) builds and retunes a full project.
- [Serving](../../architecture/serving.md) and [config store](../../architecture/config-store.md) architecture.
