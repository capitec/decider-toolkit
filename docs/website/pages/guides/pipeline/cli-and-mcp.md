---
icon: lucide/terminal
---

# CLI and MCP

The `decikit` command is for people and CI. `decikit mcp` is for agents: a Model Context Protocol server that describes flows, traces lineage, summarises runs and edits config documents. Each command calls one library function, so everything here can also be done from Python.

## Commands

Settings come from `DECIKIT_*` environment variables, or a `.env` file in the current directory. `decikit --help` lists every command, and `python -m decikit` runs the same ones.

| Command | What it does |
|---|---|
| `template NAME` | writes a starter project |
| `build [VERSION]` | stages a config version as `serve` would, warms the kernels, then stops |
| `serve` | serves the latest config version: `POST /invocations`, `GET /ping` |
| `run SOURCE SINK` | scores every file under an S3 prefix and writes the results under another |
| `ids [PATH]` | adds a durable `id=` to every step and named flow that lacks one; `--check` writes nothing |
| `check [ENTRY]` | runs the checks and exits 1 when the gate fails; see [checks](checks.md) |
| `diff BASE HEAD ENTRY` | compares a pipeline at two git revisions; see [diff and equivalence](diff-and-equivalence.md) |
| `mcp` | serves the MCP server over stdio |

## The three you use daily

```text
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

$ decikit serve --workers 1 --port 8080 --host 127.0.0.1
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8080 (Press CTRL+C to quit)
```

`template` refuses a directory that exists and is not empty. `build` exits 1 with `config version X failed to build: ...` when a version is bad. `serve` takes `--host`, `--port`, `--workers`, `--engine` and `--server`, each also a `DECIKIT_SERVE__*` or `DECIKIT_API__*` setting. [Projects and serving](projects-and-serving.md) walks through all three.

`ids` rewrites source, so it refuses to run on a dirty git tree and changes nothing the second time. `check` and `diff` exit 1 on a finding or a difference, which makes them CI gates.

## MCP

`decikit mcp` needs `pip install 'decikit[mcp]'`. The agent's host starts it as a stdio server, from the project directory so the pipeline imports:

```json
{
  "mcpServers": {
    "decikit": { "command": "uv", "args": ["run", "decikit", "mcp"] }
  }
}
```

Flows are named by import path (`module:attr`), the same `ENTRY` the CLI takes. The tools fall in four groups:

- **Read**: `discover_flows`, `describe_flow`, `inspect_step`, `lineage`, `source_context`. These return structure only.
- **Summarise**: `run_summary`, `check_report`, `checks_list`, `experiment_definition`, `experiment_results`.
- **Edit configs**: `list_configs`, `read_config`, `validate_config`, `write_config`, `patch_config`, `try_config`, and view and edit tools for trees, tables, scorecards and params. Each write builds the document first and is refused if it would not build.
- **Run**: `run_flow`, `run_experiment`, `start_debug` and `generate_ids` carry the MCP `destructiveHint`, so the host asks the user first.

Per-record values (`raw_record`, `raw_trace`, `debug_evaluate`) are off by default and return a redaction notice. Start with `decikit mcp --raw`, or set `DECIKIT_MCP_RAW=1`, to allow them. Inside VS Code the server also offers editor and debug tools.

## Next

- [Projects and serving](projects-and-serving.md) for `build` and `serve` in depth.
- [Tracing](tracing.md) for the events `raw_trace` returns.
- [CLI and MCP internals](../../architecture/tooling.md) and the [editor bridge](../../architecture/editor-bridge.md).
