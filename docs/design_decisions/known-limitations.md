# Known limitations

Gaps in the current code that users and maintainers should know about before relying on it; each was checked against `decikit/` when this file was written.

## Compilation and caching

**Object globals are keyed by identity.** A step reading an instance of a class of its own is fingerprinted with `id()` (`_engine/compile/fingerprint.py`); numbers, strings, dates, Decimals, regexes, enums, classes and plain containers of those are keyed by value. A class is keyed by its own methods' bytecode and constants, not by what its methods call, and a jitclass by its numba type, which differs per process. A helper of an installed package that a step calls is not walked: its module constants are not keyed and hidden state it reads is not linted (the step itself is still checked).
Impact: the numba disk cache from `decikit build` misses on another process, and `decikit.lab.diff` reads the step as always changed. Binding warns with `HiddenStateWarning` (`FusedEngine(strict_compile=True)` raises); put the data in literals, a config document, `param()`s or `param_table`s.

**Some objects a class holds are not seen.** An object a class of the project holds as a public attribute (`Holder.reg`) is warned about and refused under strict, but left out of the default key, so it does not key every such class by identity. A private attribute (`_reg`), a callable object, an attribute of a class from decikit or an installed package, and a class reached through a tuple or dict class attribute are neither keyed nor warned about.

**A callable object read as `module.NAME` is not seen.** The walk follows the attributes a step reads off a module, but skips any callable that is not a function, module or class (so a ufunc or `np.searchsorted` is not flagged). An instance with `__call__` read that way (`transforms.normalise(x)` where `normalise = Normaliser(mean, std)`) is neither keyed nor warned about; read as a plain global it is.
Impact: editing its data leaves the cache key and `decikit.lab.diff` unchanged. Keep the data in a document or a `param()`, or import the object by name.

**A library is versioned by the distribution of its top-level module's name.** `importlib.metadata.version("yaml")` finds no `PyYAML`, so such a library is keyed by the Python version instead.
Impact: upgrading it changes the key of a step that calls one of its jitted functions only if that function's own bytecode changed, not if only a function it calls did; clear the numba cache (`NUMBA_CACHE_DIR`) after upgrading such a library.

**Frame steps are not checked for hidden state.** `Engine.bind` lints scalar and row steps only, so a frame step reading a registry (the fraud rule set) is not warned about.
Impact: such a step also reads as always changed in a diff. Checking frame nodes needs `_renamed_frame` (relabelled frame steps) exempted first.

**The disk cache is tied to the CPU.** Cached kernels miss silently on a host with a different CPU.
Workaround: build on the serving host type, or compare `cpu_target()` recorded at build time.

**Two steps in one fused kernel cannot read one column as `Columnar` of different Item types.** Binding raises `TypeError`.
Workaround: read the column with one Item type everywhere, or give the second reader its own column.

**A kernel numba refuses only at its launch takes every step in it to Python.** A step writing a `dict`, a `list`, `bytes` or a date or time falls back alone at build, but a kernel can still fail at its first launch on a value numba only meets then (a `dict` param, a float returned for a `Decimal` output, an output declared as an `IntEnum`), and then each of its steps runs in Python. It is reported (`split at launch: ...` in `fallbacks()`, a `FallbackWarning` in fused mode, refused by `strict_compile=True`), but only when that kernel first runs, and under strict every step of the kernel needs `@allow_fallback`, even one that compiles on its own.
Impact: a Python call per row for each step of that kernel. Give the param a typed value or a `param_table`, and return what the output declares.

**Compile caches grow without eviction.** Step dispatchers, fused kernels, Arrow schema plans, the params cache and `RequestHandler._history` are unbounded.
Impact: a long-lived process that stages many versions or sees many distinct params documents leaks memory; restart periodically.

**The Arrow shim is compiled with `cc` on first import.** POSIX only, and it needs a C compiler or a cache directory the process can write to (`_engine/boundary/_arrow/_build.py`).
Impact: Windows, and slim containers without a compiler, cannot run compiled modes; the MCP editor-socket path on Windows is untested.

**`run(record)` is not instantaneous.** A short flow costs about 28 µs per record fused and 59 µs interpreted; a one-row frame through `run()` costs about 150 µs.
Workaround: serve single records as a dict through `run()`; see [serving latency](../architecture/serving.md).

**A repeated `run` on a small frame is slower fused than interpreted.** `Step.run` follows the default engine (fused when unset) and binds and builds on every call; there is no numba compile after the first call, but a measured repeat on 10 rows costs 2.1 to 2.7 times the interpreted run (+2 to +3.5 ms on the flagship, about +35 ms on the affordability example), almost all of it the build.
Workaround: `compile()` once and call the executable, or `with decikit.engine("interpreted"):` while iterating. `Step.run` caches no executable on purpose (see [engine](decisions/engine.md)).

**A compiled record call compiles again for each new pattern of null inputs.** `run(record)` on a fused pipeline specialises on which inputs are null, so the first record with a pattern not seen before compiles: about 0.5 to 2.4 s per new pattern for a 32-rule flat set and about 29 s for a 200-rule set (measured for the tree editor's e2e suite, `ui/tree-editor/e2e/data/README.md`); a pattern seen before is instant.
Impact: a served tree with many nullable features pays a compile per new pattern (up to 2^n of them) in its first requests; send representative null patterns when warming, or score through `run()`.

## Numbers

**int64 arithmetic wraps silently.** Kernels do not saturate, and interpreted mode raises `OverflowError` where fused wraps. A float turned into an int inside a step (`int(x)`, `round(x)`, `math.floor/ceil/trunc`) raises `ValueError` for NaN and `OverflowError` for inf or a value beyond int64 in a kernel, where interpreted mode returns a big int for the latter.
Workaround: `Decimal` / `Currency` for money, and the `int64_overflow` check (DCD101).

**An int past 2^53 meets a float as a float64 in a kernel.** Comparing an int with a float, `int / int` and `round(n, -k)` turn the int into a float64 first, so beyond 2^53 (about 9.0e15) a kernel answers on the rounded value: `2**53 + 1 > 9007199254740992.0` is False, `(2**53 + 1) / 3` is `3002399751580330.5` and `round(2**62, -1)` is `2**62`. Interpreted mode compares exactly and rounds once: True, `3002399751580331.0` and `4611686018427387900`.
Workaround: compare such ints with ints, and divide them with `//` and `%`, which are exact in every mode.

**`decimal.round` is approximate in two corners.** It is one ulp off on rare halfway cases just past 2^53, and approximate beyond 22 digits (`ops/decimal.py`).
Impact: only matters for very large or very precise values.

**A literal `x ** 2`, `pow(x, 2)` or `math.pow(x, 2)` can differ from libm `pow` by one ulp** because LLVM folds it into `x * x` (`types/decimal/_operators.py`).
Workaround: write a variable exponent if bit-equality with CPython matters.

**`n ** k` and `pow(n, k)` with int `n` and `k` are an exact int64 power in a kernel, so two Python results are errors there.** A kernel types the result once, so a negative `k` raises `ValueError` (CPython gives a float) and a result beyond int64 raises `OverflowError` (CPython gives a big int); `0 ** negative` raises `ZeroDivisionError` as in Python. The same holds for a literal or a variable `k` (`types/_operators.py`); interpreted runs keep Python's results.
Workaround: `float(n) ** k` where a float result is wanted.

**Float math that Python refuses gives nan or inf in a kernel.** `math.log(0.0)` is `-inf`, `math.sqrt(-1.0)` and `(-4.0) ** 0.5` are `nan`, and `math.exp(1000.0)`, `1e200 ** 2.0` and `0.0 ** -2` are `inf` on the stepped, fused and polars engines, where interpreted mode raises `ValueError`, `OverflowError` or `ZeroDivisionError` (or fails storing a complex). The other `math` functions numba compiles (`log10`, `acos`, `math.pow`, ...) behave the same way; `x / 0.0`, and `pow` and `math.pow` of zero with a negative int exponent, raise in every mode. A nan compares false against every threshold, so a rule after it takes its `else` arm.
Workaround: guard the domain in the step (`math.log(x) if x > 0 else floor`), and run edge records on a compiled engine as well as interpreted.

**Some array access is not checked in a kernel.** A step or a `@helper` raises `IndexError` for an index past the end of an array. These still read or write other memory:

- an index in a lambda or inner function given to `sorted`, `filter` and the like;
- `np.take(axis=)`, `np.take_along_axis` and `np.delete` with an index out of range;
- a function you compile yourself with `@njit`;
- `arr.flat[k]`;
- arithmetic into an array of another length (`a += b`, `np.add(a, b, out)`).

Workaround: check an index that comes from the input before using it (`0 <= k < len(arr)`), or index in the step's own body. For your own functions, use `@helper` or `@njit(boundscheck=True)`.

**Decimal does not mix with floats freely.** `float / Decimal` and `Decimal ± float` are errors in Python and kernels; a float may multiply or divide a decimal.
Workaround: `float(d)` for ratios; see the [types guide](../guides/types-and-money.md).

**A float read as an `int` must be whole.** `7.0` is accepted; `7.5`, NaN and inf raise `NotIntegralError` naming the input or step, for an `int` step input, an `int` field of a `Struct[...]` or `Columnar[...]` input, an `int` tree feature, and an `-> int` output, in frames, records and every mode. A step that reads a float another step wrote as `int` receives the float unchanged (only an `int` output is checked), and `-2**63` still reads as null in a tree.
Workaround: round in a step (`int(x)`, `round(x)`), or declare the column `float` (the tree `feature_types` entry `float`).

## Steps and flows

**A declared TypedDict that polars cannot name is typed by inference.** When a field is a date, a time or a bare `dict` or `list`, a TypedDict output's frame column is built by polars inference: a `float` field holding only ints comes out `Int64`, and a `dict[str, float]` returning `{"a": 1}` gives an `Int64` field. An int beyond int64 in an `int` field passes the check and then fails `run(frame)` with a polars `ComputeError`.
Workaround: return floats for float fields, and keep values inside int64.

**An amount inside an item is a `decimal.Decimal` for a step that reads a large list as dicts.** The gathered list of an `each` is a column of Decimals either way, but a later step that reads it as `list[dict]` gets `Currency` values below 1,024 items and `decimal.Decimal` values from there on, where `* 1.5` and `+ Currency(1)` fail (`TypeError`, never a wrong amount).
Workaround: compute the amount inside the `each`, or wrap it: `Currency(item["fee"])`.

**An amount in a NamedTuple a step declares is a float in a frame.** `-> list[Fee]`, where `Fee` is a `NamedTuple` with a `Currency` field, gives a `Float64` field, which holds about 16 digits. The same value inside an `each`, or returned as a bare `list` or `dict`, is a column of Decimals.
Workaround: declare a `TypedDict` or a `Struct`.

**A field a step declares `Text` in the TypedDict it returns holds a `Text`.** The caller gets `{"name": Text('Ann')}` from a record, an `Object` column from a frame, and an error from the polars engine. `Text` says how an input is read.
Workaround: declare the field `str`.

**A compiled step declared `-> float`, `-> int` or `-> bool` that returns an array with a dimension gives its first element.** `return np.array([x, y])` answers `x` on the stepped, fused and polars engines, and is refused in interpreted mode. The array of no dimensions that `np.where` makes of one row's values is its value on every engine.
Workaround: return one element (`a[0]`), or declare `list[float]` and return a list (`a.tolist()`).

**A JSON array that sends one text input as text in one row and as a number in another reads both as text.** polars makes the column text before the conversion rules see it, so `[{"postal": "0071"}, {"postal": 71}]` gives `"71"` for the second row. A number in a single record, or in every row of an array, is refused.
Workaround: send a text field as text in every row.

**A frame cannot hold a time with a plain offset that an `each` of 1,024 items or more returns.** polars gathers a list that long, and it nests no Python objects: `run(frame)` raises `InvalidOperationError: nested objects are not allowed`. A UTC time or a named zone works, and so does any time in `run(record)`.
Workaround: return UTC (`ts.astimezone(timezone.utc)`).

**The row a refusal names on the polars engine is counted within its batch.** The engine hands a segment its rows in batches, and the conversion rules see one batch.
Impact: look for the named value in the column, or run the frame on the fused engine for its row.

**A typed reader of the list column an `each` keeps is refused.** `each(..., output=...)` leaves its input list in place, but the `each` reads that column as `list[dict]`, and every typed reader of an input column must declare the same type, so a `Columnar[Item]` or `list[Item]` reader of it raises `WiringError` (`p/flagged reads input column 'items' as list[dict], but p/count reads it as list[Item]`).
Workaround: declare that reader `list[dict]`; it then runs in Python.

**A frame step's text, time, list or record column keeps the dtype it was returned with.** Its `writes` type says which kind of value the column holds, and another kind is refused, but only numbers, bools, Decimals and dates are converted: a `list[float]` column returned as `List(Int64)`, or one declared `pl.Enum` returned as `String`, stays so (`run/returned.py`). The contents of a bare `list` or `dict`, and the fields of one TypedDict read as another, are not checked either.
Workaround: cast in the step to the exact dtype a consumer needs.

**An all-null output of a type polars cannot name comes back `Null`.** An all-null or empty output takes its declared dtype when the annotation names one: numbers, `str`, `bytes`, `date`, `datetime`, `time`, a `Literal` of strings, `list[T]` of those, `Struct[...]`, `Columnar[...]`, a `TypedDict` of numbers, text, bools and amounts, and a `Decimal` or `Currency` (`Decimal(38, scale)`). A bare `dict` or `list`, `list[dict]`, `dict[str, T]`, `timedelta`, a `Literal` of numbers and a `TypedDict` with a field outside those take their dtype from the values (`declared_dtype` and `annotated_dtype` in `_engine/run/state.py`). So does an `each`'s gathered list whose item or body output has no declared type, or whose items hold a field the declaration lacks. The polars engine types the others from the declaration, so it differs from the numba engines there only, and `assert_equivalent` accepts that.
Impact: such a column's dtype depends on the data; declare a typed shape where a consumer needs a fixed schema.

**`run(record)` returns a plain `dict` or `list[dict]` output as the step built it; a frame row returns what polars made of it.** The record path hands back the Python value, while `run(frame)` stores the column as a polars struct or list of structs (`_series` in `_engine/run/state.py`). So a frame row has every key any item of the column has (every declared key, for an `each`'s list), `None` where an item lacked it (`"changes": {}` comes back as `{"amount": None, "grade": None}`), keys in the struct's field order rather than the item's, an int beside a float as a float, and a non-string key as text. A declared shape (`TypedDict`, `list[float]`) still turns an int the step returned for a float field into a float in the frame only, and a `Struct` or `Columnar` field does the same between engines: an int returned for a float field stays an int from `run(record)` on the interpreted engine and is a float from a kernel (equal under `==`). Loan granting's `waterfall_rules` and consolidation's `classified_accounts`, `settlements`, `scenarios`, `chosen_offer`, `runners_up` and `execution_package` differ this way between a record and a one-row frame.
Impact: compare such outputs by value with missing keys read as `None`, or declare a `Struct`/`Columnar` shape, whose fields are fixed. Round-tripping the record path's value through the same polars build would make the two equal at about 57 us per `dict` and 250 us per twelve-item `list[dict]` output per record.

**A `param_table` value is a numpy scalar in interpreted mode.** Arithmetic on it follows numpy, so `x / t.d[0]` with a zero gives `inf` and a warning where fused raises `ZeroDivisionError`.
Workaround: convert with `float(t.d[0])` in the step, or guard the divisor.

**Flow files cannot express everything.** `optimise(record=...)` takes a `TypedDict` class, so it is Python only.
Workaround: write those steps in Python.

**A debug `Session` is a replay, not a live run.** Frame steps read inputs from the frame so they miss an input override, and an edit inside a loop reruns the loop from its first iteration (`_engine/debug/session.py`, `edit.py`).
Impact: stepping through frame steps after an override can show the original input.

**`run()` scores the whole frame as one batch.** Nothing splits it (only the experiment runner slices, at 100,000 rows), so memory grows with rows × (inputs + outputs): about 11.7 KB a row at 400 inputs and 633 outputs.
Workaround: split very large frames and concatenate the results.

## Checks and diff

**Source checks need source files.** Steps defined with `exec` (GUIDE examples) or in notebook cells get no AST findings.
Workaround: define steps in modules.

**Several checks are heuristics.** DCD003 (mutation), DCD109 (accumulators) and DCD503 (int64 range) are not flow-sensitive and may miss or over-flag; DCD104 treats any earlier test mentioning the divisor as a guard.
Impact: a quiet report is not a proof; use the `suppress_checks` field for known false positives.

**`constant_output` (DCD506) only checks outputs.** A branch arm that no row takes is not detected on data.
Impact: dead arms are found only by the static structure checks.

**Table overlap and gaps skip tables over 40 rows,** and tree/table reachability needs the `prove` extra (`z3-solver`); without it the z3 checks are reported under `skipped`.
Workaround: `pip install 'decikit[prove]'`; split very large tables.

**`diff.prove` stops at the IR hash and z3.** There is no normalised-document tier, no threshold-enumeration tier and no `first_divergent_step`.
Impact: an arithmetic change that preserves outputs reads as `identical=None`, not proven equal.

**`checks.yaml` is found from the current directory,** as datasets are, so `decikit check` and the MCP `check_report` depend on the working directory.
Workaround: pass `--config` / `config=` explicitly.

## Polars engine

**Warnings come twice on the polars engine.** A `HiddenStateWarning`, a `FallbackWarning` and the warning about an input column named like a param fire once for the whole pipeline (which the engine binds to run records and to check each `run` on zero rows) and once for the segment that holds the step, under the `default` warnings filter too.
Impact: noise only. Fixing it means `run(lazy_frame)` no longer runs the whole pipeline on zero rows: shadowing from its produced names, params through `check_namespaces`, and the final columns computed statically.

**The polars engine refuses an output it cannot type.** A column crossing a frame step or reaching the output must have a polars dtype before the first row, so a step returning a bare `dict` or `list` there raises `EngineError` naming the step. None of the 12 examples is refused this way.
Workaround: annotate the output (`TypedDict`, `list[float]`, `Struct[Item]`), or run on the numba engine.

**The polars engine sees an in-place edit of a params document; the numba engines do not.** `run` re-prunes the document for each segment, so editing the dict you passed between two `run` calls changes the polars answer, while a numba engine keeps the values it first validated.
Workaround: pass a new dict (the documented contract for every engine).

**A fallback step's error counts the row from the start of its batch.** When the plan streams, the `in step <path>, row <k>` note of a step that runs in Python is the row within the batch polars handed the segment, not within the frame.
Workaround: run the same frame on the fused engine to find the row.

**A frame step that declares its reads sees only the batch.** On the polars engine it gets the input columns and the values earlier segments pass on; on the fused engine it also sees every intermediate in scope.
Impact: only a frame step that reads a column it did not declare differs. Declare every column it reads.

## Serving

**`RequestHandler.process_fn` runs the pipeline on the event loop.** With Starlette one worker serves requests one at a time, so `nogil` kernels never overlap inside it.
Workaround: run several worker processes; moving scoring to a thread pool is untested and should be measured first (`engine/concurrency.md`).

**`decikit serve` fails when `os.cpu_count()` is `None`** and no worker count is set (`_settings.py` computes `os.cpu_count() * 2 + 1`).
Workaround: set `serve.workers` explicitly in restricted containers.

**Arrow request bodies reach the kernels without a full validation pass.** `serving/_parse.py` reads Arrow IPC with polars, and the boundary shim reads string views with nanoarrow's unchecked accessor, so a malformed view that polars accepts could crash the worker. Whether polars rejects such views was not tested.
Workaround: accept Arrow bodies only from trusted callers, or serve JSON.

**A zone-aware timestamp in a request is a column of Python objects, unless the pipeline has a frame step.** `coerce_frame` keeps each offset a JSON, JSONL or CSV array was sent with, which no polars column can hold (one zone per column, and no `-05:30`), so in a pipeline of row steps such a `datetime` input, and a zone-aware `datetime` output, is a `pl.Object` column; naive timestamps and dates stay typed. A step gets exactly what a record gives. The reply writes the column as ISO text in every format (a `String` in Arrow and parquet, where a naive batch's is a `Datetime`), and a custom `output_fn` that writes the frame itself must do the same. `exe.run(frame)` returns such an output as an object column too, not `Datetime(tz)`, unless every value shares one zone polars can name (a `ZoneInfo` from a typed input column, or UTC).
Impact: in a pipeline with a frame step, a record's offsets are already turned into UTC (its frame step reads them from a polars frame, and its row steps agree with that), so an array gets UTC too and the two agree; a record in a row-step pipeline keeps its offset. Making a record keep its offset beside a frame step is not done.
Workaround: convert in the first step (`ts.astimezone(...)`) to one zone, or read the timestamp in a row step.

**Zone-aware and naive timestamps cannot share a column.** A request input that mixes them, between the rows of a batch or inside one record's list or struct, is refused (a 400), and so is a batch whose `datetime` output (top level or nested) mixes them at one place (an `EngineError`), because a polars column has one zone or none. A declared `list[datetime]` output (or another declared list holding a `datetime`) is built with polars' naive type, so its aware values come back as naive UTC times (`10:00+02:00` as `08:00`, no offset) when they share one named zone, as from a typed `Datetime(tz)` input, and always in a frame-step pipeline; offsets from a request in a row-step pipeline are kept.

## Analytics

**An Information Value can be slightly negative.** `bin_table` multiplies each bin's smoothed WOE (0.5 added to every count) by the unsmoothed share difference, as Credit Crate's `iv_table` does, so when a class total is small the two can disagree in sign: 1,000 goods and 10 bads split 120/880 and 1/9 give an `iv` of -0.0029 where the unsmoothed formula gives +0.0041.
Impact: only a feature with almost no information is affected; it ranks below 0 in `feature_scores` and fails any `min_iv`. Using one set of shares in both factors would change every IV from Credit Crate's numbers.

**A weight is a row count.** A row of weight 2 counts as two rows in `bin_table`, `fit_bins`, `iv`, `feature_scores`, `select_by_iv`, `roc_auc` and `gini`, and in `OptimalBinning`'s size and event limits, so data aggregated to counts (`group_by("x", "y").len("w")`, then `weight="w"`) gives the row-level WOE and IV. The WOE and IV smoothing adds half a row (0.5 of weight) to the goods and the bads of every bin and of the totals, so weights summing to a small total count as little data and are smoothed hard: weights of 1/1000 on 1,000 rows turn a WOE of [-0.71, +1.42] into [-0.41, -0.05].
Impact: a caller with relative or sampling weights (normalised to sum to 1, or 1/1000) should scale them so a typical row weighs about 1, e.g. `w / w.mean()`. `QuantileBinning`'s cuts depend only on the weights' ratios.

## Tree editor dataset stores

**A data source's own error carries the driver's message.** An unexpected error is logged and the browser gets
"unexpected server error", but the dataset stores wrap driver failures (psycopg, S3, DuckDB) in `DatasetStoreError` with
the original text, which users need for bad SQL; a Postgres or S3 failure can so show a signed-in user its host.

## Tree editor live editing (`DSP_LIVE_COLLAB`)

**The log keeps 5000 versions and 30 days per project** (`DSP_LIVE_LOG_KEEP_VERSIONS`, `DSP_LIVE_LOG_KEEP_DAYS`, the
owner's defaults). A busy project can write 5000 live versions in about an hour, and an offline batch made on
an older version is refused (it stays downloadable). The count also caps REST saves, each logged as its diff: 5000
one-rule saves of 521 rules take about 5.5 MB, mostly the snapshot every 100 versions (68 KB as stored). A save that
gives every rule a new id logs 1.4 times the document (255 KB of JSON).

**Opening a flat-rule project whose rules have no ids draws it twice.** The first live connection of a writer stores
ids for its rule nodes as a new version (so opening it changes its version), and the editor, which loaded the
document without them, draws every rule card again a moment after it shows: an open menu closes (strict xfail
`test_a_menu_opened_before_live_editing_connects_stays_open`), and 521 rules render twice. Projects created or
imported through the API have no ids. The fix is a choice: stamp ids when the editor loads the project (a GET that
writes) or when a document is stored, or keep the cards' keys across the stamp.

**Some e2e stories have no live counterpart.** The whole e2e suite passes with `DSP_LIVE_COLLAB=true`, but its
REST-only save stories are skipped there, and no live test covers a slow or failing live Save, an edit made while a
live Save waits, a server failing on node-editor edits, or a reader's edit in the node editor.

**Smaller gaps.** A REST save that only turns an int into an equal float (`5` to `5.0`) logs no ops, so the stored
document holds `5.0` while the log and open editors hold `5`; live edits already behave this way. Leaving a page within 150 ms of an edit (after confirming the unsaved-changes prompt) drops that
edit. Clicking a subtree in the node editor leaves "Unsaved changes" showing while live, and a remote version clears
the subtree list's highlight. A deadlock or serialization failure (SQLSTATE 40) closes the socket as an error the
client counts, not as transient. Two browsers connecting nodes at once can make a cycle (validation reports it).
`lib/background-token-refresh.ts` pings `/api/auth/config`, a public path, so it never renews a session (only edits
and other API calls do). `result_idx` points at output rows by index, so a merge can keep two edits that point at
the wrong row together. The offline merge falls back to validating under the row lock when a project is edited
faster than a validation (every ~170 ms on 521 rules), so ten simultaneous offline batches finish in about 7 s. A
live Save waits for the server's validation of the version it saved, and drops one for an older version: when the
validator fails, or someone else edits faster than validation runs, it waits 15 s and says "Saved, not validated
yet".
