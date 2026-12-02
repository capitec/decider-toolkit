# Query datasets

Read this before changing `QueryStore`, `QueryEngine` or the `dataset_queries` table in the tree editor backend.

## A saved query is a table of a query store; the queries live in one Postgres table

- `QueryStore` lists its saved queries as its tables, so search, schema, preview and permissions work unchanged. `dataset_queries` holds them for every query store, keyed by `(store, name)`; the store's name comes from its settings key.
- Why: a query as a table needs no new UI path, and one table needs one migration however many stores exist.
- Not: queries inside the project document (they would have to be copied to every user of the dataset), or a table per store.
- `get_dataset` is async on every store, so a query store can run (or reuse) the unload and hand the result out as a `FolderDataset` that carries its own storage.

## Every query is a single read-only SELECT with a row limit that is always applied

- `limited()` parses with sqlglot, refuses anything but one SELECT (and `SELECT INTO`), and runs the regenerated SQL wrapped as `SELECT * FROM (<query>) LIMIT n`, so the query's own LIMIT cannot exceed ours. `n` is required and capped by the engine's `max_rows`.
- The query is checked when saved and again when run.
- Why: the engine runs with one shared warehouse role, so the guard is the only thing between a user and a write.

## Results are unloaded as parquet and reused for a configurable time

- `UnloadingEngine` writes each run to its own folder under `cache_path/<sha256 of identity+SQL>/<run id>/data/` and rewrites `meta.json` only when the unload is complete. The result is fresh while `meta.json` is younger than `cache_ttl_minutes`.
- `refresh=True` (the preview's `?refresh=true`, which needs edit permission) unloads again regardless of age.
- Why: a reader never sees a half-written result and a refresh never changes files under a reader; no lock is needed. Two simultaneous misses both unload and the last one wins.
- Not: a distributed lock (cost saved is one duplicate unload); deleting old runs in code (use a bucket lifecycle rule).

## Engines are plugins

- `QueryEngine` is a registry root (entry-point group `decikit.query_engines`). A subclass of `UnloadingEngine` only implements `_unload(sql, target)`.
