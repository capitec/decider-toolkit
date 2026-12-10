# {{name}}

- `pipeline.py` (under `src/{{name}}/` if made with `--src`): the steps, and `build()`, which returns the pipeline.
- `inference.py` (same place): the `Handler` that serves it; override its `*_fn` methods to change request handling.
- `configs/<version>/`: one directory per config version; `params.json` is the params document.
- `sample_request.json`: one request; `decikit build` warms the kernels with it.
- `.env`: the `DECIKIT_*` settings `decikit build` and `decikit serve` read.

`import {{name}}` resolves to the project directory itself, or to `src/{{name}}` with `--src`. Run the commands below from the project root.

```bash
pytest -q
decikit build
decikit serve
curl -s -d @sample_request.json -H 'content-type: application/json' localhost:8080/invocations
```

`decikit guide` explains the rest.
