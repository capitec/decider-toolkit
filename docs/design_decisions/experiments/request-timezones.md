# What time zone does a step see, and what should a request keep of the one it was sent?

Date: 2026-12-09 · Scripts: spikes in `.scratch/tz/` (not kept): `matrix.py`, `object_col.py`, `pl_probe.py`, `nested_today.py`, `bench.py`, `designs_cost.py`, `prof.py`, `fuzz.py`

## Purpose
`"2026-01-15T10:00:00+02:00"` reaches a step with its offset (`ts.hour == 10`) as a single JSON record, but as UTC (`ts.hour == 8`) inside a JSON array. The two paths must agree, and the owner does not want a caller's zone thrown away if someone cares about it. Map what happens today on every path, compare the designs that could make the paths agree, and price the parse, since the array path got about ten times slower when it moved from polars format inference to per-value validation.

## Method
- Behaviour: a step `probe(ts: datetime) -> str` returning `f"{ts.hour}|{ts.tzinfo}|{ts.isoformat()}"` (and one declared `date`), sent as naive, `Z`, `+02:00`, `-05:30` and a mixed batch through `RequestHandler.process_fn` (JSON object, JSON array, JSONL, CSV, Arrow stream), through `exe.run(record)` and `exe.run(frame)`, on the interpreted, stepped and fused engines, and through `compile("polars")`. polars 2.2.0, CPython 3.14.
- Cost: `coerce_frame` alone on a frame of one `date` and one `datetime` string column plus an int column, 10k and 100k rows, median of 15 and 9 runs on a shared box (absolutes move 20 to 30%, ratios less). Compared: the parent (`eb69e969^`, polars format inference), the tip (`cb324b60`, per-value pydantic) and the candidate fast path, which checks every value against one ISO grammar with a single regex pass and parses the column in one vectorised polars call, falling back to the per-value parse for any value off the grammar.
- Equivalence of the fast path: 30,000 mutated strings (digits, separators and suffixes swapped, `:60` seconds, month 13, 24:00, `.1234567`) for `datetime` and `date`, single-value columns, compared with the per-value parse: same value, same refusal, same `tzinfo` repr wherever the fast path answered (11,461 hits).

## Result

**What a step sees today.** The three numba engines gave identical answers on every row: a `date` or `datetime` input has no kernel type, so the step runs in Python on all of them and receives whatever object the boundary built.

| Path | naive | `Z` | `+02:00` | `-05:30` | mixed batch |
|---|---|---|---|---|---|
| JSON object | 10, no tz | 10, UTC | 10, `+02:00` kept | 10, `-05:30` kept | n/a |
| JSON array, JSONL, CSV | 10, no tz | 10, UTC | **8, UTC** | **15, UTC** | all aware: converted to UTC; naive with aware: 400 |
| `exe.run(record)`, python datetime | as given | as given | as given | as given | n/a |
| `exe.run(frame)`, typed column | the dtype's own zone | | | | one zone per column |
| Arrow stream (typed column) | no tz | UTC | zone of the column (`Africa/Johannesburg` read as 10, `+02:00`) | | one zone per column |
| `compile("polars")` | typed column, zone kept | | | | |

- Date strings: `date` refuses an ISO timestamp with `Z` or an offset on every path (400), so only `datetime` has the question.
- Nested (`list[Event]` with a `datetime` field): a record keeps `+02:00` and `Z`; an array turns both to UTC (hours 8 and 10); an array mixing naive and aware inside one struct column is an uncaught `TypeError` from polars (a 500), because `pl.from_dicts` raises `TypeError`, not `PolarsError`, for a struct supertype.
- The JSON array path holds one polars type per column, which is why it converts: a `Datetime` column has one zone (or none).
- polars can only hold a time zone it can name: `+02:00` became `Etc/GMT-2` (tzinfo `ZoneInfo('Etc/GMT-2')`), and `-05:30` raised "unable to parse time zone". A typed column cannot keep an arbitrary offset.
- A kernel never holds a `datetime`. A step declared `int` that reads a `Datetime` column receives the int64 storage: the UTC instant in the column's unit (1768471200000000 for naive 10:00, UTC 10:00 and the Johannesburg local view of that instant; the unit is `ms` for a millisecond column). The zone is dropped, the instant of an aware value is kept, a naive value counts as UTC.
- A `pl.Object` column of Python datetimes (each with its own offset) reaches the step intact on all three engines, next to compiled kernel steps; the step's `repr` shows the exact `timezone(timedelta(...))`. It cannot be written: the echoed input column makes `write_json`, `write_ndjson`, `write_csv` and `write_parquet` raise "cannot write 'Object'" (Arrow IPC writes).

**Designs.**

| | Record and array agree | Zone kept | Mixed offsets in one batch | What a step author sees | Breaks for existing users |
|---|---|---|---|---|---|
| A. UTC everywhere | yes, if the record path also converts | no: only the instant | fine (one UTC column) | `ts.hour` is the UTC hour, `ts.tzinfo` UTC | record callers sending `+02:00` get hour 8 instead of 10 |
| B. Typed column, one zone | no: record keeps its fixed offset, array a named zone (`Etc/GMT-2`) | one zone per column | refuse (400), or convert to the first (changes the others' wall time); `-05:30` cannot be a column zone at all | `ts.tzinfo` a `ZoneInfo` | batches with two offsets become 400s |
| C. Zone declared on the input | yes by construction | no, but defined: every value is converted to the declared zone (`Africa/Johannesburg`), so wall time is the pipeline's, not the caller's | fine | `ts.hour` in the declared zone | none (opt-in); needs a new annotation and a rule for naive values (taken as that zone, or refused) |
| D. An existing tz notion | none usable: the only zone notion in decikit is `time_zone` in the serde schema and the output-dtype comparison in `gathered.py` and `host.py`, both on frames, not on request inputs | | | | |
| E. Keep each value as the record path built it | yes by construction: the array holds the same Python objects the record path hands over | exactly, offset included | fine: each row has its own | `ts.hour == 10`, `ts.tzinfo` the same object type as a record's | none for records; arrays now see the offset instead of UTC |

E in detail: a naive-only or date column stays a typed polars column (fast, typed, writable); a column holding any aware value becomes a `pl.Object` column of the validated Python datetimes. The echoed input column must be turned into ISO text on output (what the record path already prints, `2026-01-15T10:00:00+02:00`). Nested aware values and a nested naive/aware mix use the same fallback instead of erroring. A typed column from `exe.run(frame)` or Arrow is untouched: its own zone is kept.

**Cost of the parse**, `coerce_frame` on a `date` and a `datetime` column, median ms:

| Rows | Values | parent | tip | A (vectorised `%#z`, UTC) | C (A + `convert_time_zone`) | E |
|---|---|---|---|---|---|---|
| 10k | naive | 4.9 | 41.0 | n/a | n/a | 5.7 |
| 10k | all `Z` | refused | 58.3 | 5.3 | 5.2 | 11.3 |
| 10k | all `+02:00` | refused | 56.0 | 4.8 | 5.1 | 11.8 |
| 10k | mixed offsets | refused | 57.8 | 5.1 | 5.1 | 12.9 |
| 10k | with `.123456` | 4.9 | 41.2 | | | 10.0 |
| 100k | naive | 42.2 | 479.5 | n/a | n/a | 36.1 |
| 100k | all `Z` | refused | 650.4 | 44.8 | 45.5 | 96.3 |
| 100k | all `+02:00` | refused | 652.6 | 50.9 | 49.1 | 108.4 |
| 100k | mixed offsets | refused | 678.3 | 47.8 | 48.7 | 106.2 |
| 100k | with `.123456` | 43.5 | 495.1 | | | 80.7 |

The parent, tip and E columns time `coerce_frame` on the `date` and the `datetime` column (`bench.py`); the A and C columns time the `datetime` column alone (`designs_cost.py`, which also gives E alone: 8.9 to 11.3 ms at 10k, 88.5 to 102.3 ms at 100k, and the parent alone: 3.8 and 37.0 ms).

- The fast path makes naive and fractional timestamps as cheap as the parent (0.9 to 1.2x for naive, 1.9x with fractions because `%.f` parses 4x slower than a fixed format) and 6x cheaper than the tip; E on aware values is 2.3 to 2.6x the parent's naive time, 100 ms for 100k rows.
- Where E's time goes at 100k aware rows: one regex pass with groups 18 ms, vectorised naive parse 10, `to_list` 35 (creating 100k datetimes is the floor: `fromisoformat` in a loop is also 35), the `replace(tzinfo=...)` loop 12, date column 8. The parent had no aware path to compare with.
- A typed UTC column (A, C) is 1.2 to 1.4x the parent; the extra cost of E is the cost of keeping the offsets as objects.
- A whole 100k-row naive request takes 520 ms on the tip, 178 ms of it the step run (`exe.run(frame)` of a one-line step), so the parse was 90% of it; with the fast path the parse is about 40 ms of it, and an aware batch adds about 100 ms to a 180 ms run.
- A value off the grammar (a space separator, seven fractional digits) sends the whole column to the per-value parse: the tip's cost, 4.8 to 6.8 ms per 1k rows.

## Decision
Design E, with the fast path: the one design that gives the step the same object on every path, keeps every offset (including `-05:30` and mixed batches), needs no new annotation and breaks no record caller. Its price is an Object column for aware batches, serialised as ISO text on output, and 2.3 to 2.6x the parent's time on aware batches (naive and date columns are 0.9 to 1.2x). A declared zone (C) is the right next step for pipelines that want wall time defined by the pipeline rather than the caller; it composes with E (convert after parse) and is not built here. Design A is cheaper (1.2 to 1.4x) but discards the offset the owner wants kept. See [serving](../decisions/serving.md).

## Review and decision
An adversarial review of design E as first built (`34b3361f`) found it kept the zone in an array but not the agreement with a record in every pipeline:
- A pipeline with any frame step runs a record through a polars frame, which turns every offset into UTC, so the same record gave `ts.hour == 8` as a record and 10 as an array.
- A frame step reading an aware column, or nested aware fields, met a `pl.Object` column and raised a polars error (a 500) where the original code gave a typed `Datetime(UTC)`.
- `State._series` took a datetime output's type from its first row: a naive and aware batch dropped an offset or relabelled a naive time as UTC, and an all-aware output came back as UTC in an array reply but with its offset in a record's.
- The reply's echo changed type with the batch (`Datetime` or `String` in Arrow and parquet; `T` or space in JSON), the reply step cost 125 to 148 ms per 100k rows (a direct `String` series is about 90 ms), and the commit overstated "every engine" (only the three numba engines serve) and "12x faster" (against the unreleased intermediate state, not the original).

The owner chose option A for the frame-step pipelines and kept E for row-step pipelines:
- The array path does what the record path does for the same pipeline. Row steps only: each offset kept (E). Any frame step: one vectorised parse to a typed `Datetime(UTC)` column, nested fields typed as before.
- Zone-aware and naive timestamps in one column are refused (400) at any depth; different offsets that are all aware stay allowed in row-step pipelines.
- A datetime output is never typed from its first row: aware outputs of a row-step plan are kept as objects, naive ones typed, a mix is an error. The reply writes aware echoes and outputs as ISO text in every format.
- Not done, a follow-up: making a record keep its offset beside a frame step (F21 in `FEATURES.md`); until then a frame-step pipeline sees UTC from both paths.

Cost of the shipped parse, `coerce_frame` on a `date` and a `datetime` column, median ms (original code `2344d9c6`, row-step pipeline, frame-step pipeline):

| Rows | Values | original | row steps | frame step |
|---|---|---|---|---|
| 10k | naive | 5.8 | 5.7 | 5.7 |
| 10k | with `.123456` | 4.9 | 9.8 | 9.6 |
| 10k | all `Z` | refused | 12.5 | 9.9 |
| 10k | all `+02:00` | refused | 13.0 | 10.7 |
| 10k | mixed offsets | refused | 13.5 | 10.0 |
| 100k | naive | 42.0 | 37.6 | 37.3 |
| 100k | with `.123456` | 44.1 | 79.3 | 79.1 |
| 100k | all `Z` | refused | 104.4 | 77.5 |
| 100k | all `+02:00` | refused | 114.6 | 81.7 |
| 100k | mixed offsets | refused | 116.9 | 83.2 |

Script: `.scratch/tz/bench3.py`; the reply step, `bench_print.py` (8 ms at 10k rows, 89 ms at 100k).
