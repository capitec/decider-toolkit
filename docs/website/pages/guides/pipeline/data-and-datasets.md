---
icon: lucide/database
---

# Data and datasets

Checks, diffs and experiments all need records to run over. The lab reads JSON, CSV and Parquet files (the formats a Redshift `UNLOAD` writes) into polars frames. Serving never uses this: a served pipeline gets its records from the HTTP request.

## Example

```python
import polars as pl
from decikit.lab._load import LoadedData, read
from decikit.lab._formats import scan

with open("/tmp/loans.jsonl", "w") as f:
    f.write('{"client_id": "C-1", "income": 1000.0, "debt": 350.0}\n'
            '{"client_id": "C-2", "income": 500.0, "debt": 400.0}\n')

frame = read("/tmp/loans.jsonl")
print(frame)

lazy = scan("/tmp/loans.jsonl")
print(lazy.filter(pl.col("debt") > 360).collect().to_dicts())

loaded = LoadedData.from_frame(frame, dataset="loans")
print(loaded.row_count, loaded.columns, loaded.fingerprint[:12])
```

```text
shape: (2, 3)
┌───────────┬────────┬───────┐
│ client_id ┆ income ┆ debt  │
│ ---       ┆ ---    ┆ ---   │
│ str       ┆ f64    ┆ f64   │
╞═══════════╪════════╪═══════╡
│ C-1       ┆ 1000.0 ┆ 350.0 │
│ C-2       ┆ 500.0  ┆ 400.0 │
└───────────┴────────┴───────┘
[{'client_id': 'C-2', 'income': 500.0, 'debt': 400.0}]
2 (('client_id', 'String'), ('income', 'Float64'), ('debt', 'Float64')) ae74d1101a03
```

## How it works

1. `read(source)` returns a polars `DataFrame`. The suffix picks the format: `.json`, `.jsonl` and `.ndjson` are JSON, `.csv` is CSV, `.parquet` is Parquet. A `.json` file may hold one object per line or an array of objects.
2. `scan(path)` returns a `LazyFrame`, so polars can push filters and column selection into the file.
3. `LoadedData.from_frame(frame, dataset=...)` wraps a frame with the schema, row count and content fingerprint that an experiment run records. The fingerprint is a SHA-256 over the schema and every row, so unchanged data gives the same value.

## Variations

`read` also takes bytes, which have no suffix, so pass `format=`. A polars `DataFrame` comes back unchanged.

```python
df = read(b'{"income": 1000.0}\n{"income": 500.0}\n', format="json")
print(df.height)
```

```text
2
```

CSV types are inferred by polars, so a code such as `0071` is read as the number 71, which an input declared `str` refuses. Read such a file with polars and name the column's type: `pl.read_csv(path, schema_overrides={"postal": pl.String})`. A CSV request to a served pipeline does not need this: serving reads the columns the pipeline takes as text as text.

## Record keys

A key is the column that identifies one record, for example `client_id`. Pass it where a result has to point back at a record: `key="client_id"` in `diff.outputs` ([Comparing versions](diff-and-equivalence.md)). Never use a row number, because row order is not stable across loads.

## Common mistakes

!!! warning "A file without a known suffix"
    `read("loans.txt")` raises `LoadError: could not load 'loans.txt': no data format given; ...`. Rename the file or pass `format="json"`, `"csv"` or `"parquet"`.

!!! warning "`--data` takes a file path"
    `decikit check --data` and `decikit diff --data` read a data file. They do not look up a dataset by name.

## Next

- [Comparing versions](diff-and-equivalence.md) and [Experiments](experiments.md) take the frame you load here.
- [Lab: data](../../architecture/lab/data.md) for the loader internals.
