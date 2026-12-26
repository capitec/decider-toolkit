# The data boundary

A kernel reads typed, contiguous numpy arrays: float64, int64, bool and `(address, length)` string
spans. Data arrives as a polars frame (Arrow memory) or as a Python dict for one record. The
boundary moves values from one to the other with one export per frame and as few copies and Python
calls as it can, hands back each column's nulls as a mask for the runner's null policy, and refuses
what it cannot read by naming the column.

It lives in `decikit/pipeline/_engine/boundary/`:

| File | What it holds |
|---|---|
| `boundary/convert.py` | the conversion rules: what each declared type takes, how it is stored, and how a refusal is worded |
| `boundary/extract.py` | `extract_frame`: every declared input of a frame in one Arrow export |
| `boundary/errors.py` | `ArrowKindError`, `OutOfRangeError`, `ArrowImportError` |
| `boundary/_arrow/_build.py` | builds the C shim with `cc` into a content-keyed cache |
| `boundary/_arrow/_shim.py` | loads it with `ctypes` and declares every function's signature |
| `boundary/_arrow/plan.py` | `FramePlan`: what depends only on the declared columns |
| `boundary/_arrow/view.py` | `FrameView`: binds one frame at a time, reads its columns |
| `boundary/_arrow/nested.py` | `read_nested`: a `list<struct>` column as flat field arrays plus offsets |
| `boundary/_arrow/kernels.py`, `intrinsics.py` | numba loops and intrinsics that call the shim through raw addresses |
| `boundary/_arrow/doctor.py` | `diagnose()` |
| `boundary/_arrow/c/shim.c`, `vendor/` | the C shim and vendored nanoarrow 0.9.0 |

The runners call it from `State.from_frame` in `decikit/pipeline/_engine/run/state.py`, from the span
builder in `run/representations.py`, and from `build_struct` and `build_ragged` in
`compile/structs.py` and `compile/rows.py`. What the kernel does with the arrays is on
[compilation](compile.md); what a span or a decimal means inside it is on [kernel
semantics](kernels.md).

## A frame, traced

<div class="diagram" markdown>
![A polars frame goes through _schema_plan, cast_frame and one Arrow export; the C shim imports it, resolves each column and fills one buffer; numpy views over that buffer become ExtractedColumns, then State arrays, then the runner applies each reader's null policy and launches the kernel](../../../assets/diagrams/engine-boundary-frame-path.svg)

*The path of a frame from polars to a kernel's `cols` tuple.*
</div>

`Executable.prepare(df)` first casts any column of polars' `Null` dtype (an all-null column, or a
list of all-empty lists) to the type its readers declare. A column no step reads keeps its dtype. Then
`State.from_frame` calls `extract_frame` for the plan's typed inputs (`float`, `int`, `bool` and
`Decimal`), all read as OPTIONAL so that nulls survive as a mask. Each reading step applies its own
policy later, in the runner. Every other input column (a `str`, a list, a struct, a date) is held to its
declared type by `store_series` and kept as Python objects, together with the polars Series it came from, so a `Text` or `Columnar[...]` reader
can still read that column's Arrow buffers in place (`State.source`).

`extract_frame(frame, inputs)` does this:

1. `_schema_plan(inputs, columns, dtypes)` is cached by the whole schema. For each input, which
   must be a column of the frame, it decides from the dtype alone whether the import reads it
   natively or it has to be converted first.
2. `cast_frame` puts the converted columns into a clone with `replace_column`, which the source comment puts
   at about 10 µs a column against about 40 µs through `with_columns`. The caller's frame is
   never re-typed.
3. A `FrameView` for the plan is taken from a per-thread pool, bound to the frame, and asked
   for its columns: one export, three C calls, one allocation.
4. Each column becomes an `ExtractedColumn(values, validity)`. Every input reads as OPTIONAL,
   whatever its declared policy: a null keeps its kind's default value and clears its bit in
   `validity`, which is `None` for a column with no nulls.

For a loan frame:

```python
df = pl.DataFrame({
    "net_income": [9200.0, 4100.0, None],
    "age": pl.Series([34, 51, 29], dtype=pl.Int32),
    "employed": [True, False, True],
    "employer": ["GOV HEALTH", None, "acme"],
    "principal": pl.Series([Std("1000.50"), Std("2.5"), Std("12.345")], dtype=pl.Decimal(18, 3)),
})
inputs = [Input("net_income", float, NullPolicy.OPTIONAL), Input("age", int),
          Input("employed", bool), Input("employer", bytes, NullPolicy.OPTIONAL),
          Input("principal", Currency)]
ex = extract_frame(df, inputs)
```

`ex.columns` holds:

```text
net_income  dtype=float64 shape=(3,)   validity=[True, True, False]
            values [9200.0, 4100.0, nan]
age         dtype=int64   shape=(3,)   validity=None
            values [34, 51, 29]
employed    dtype=bool    shape=(3,)   validity=None
            values [True, False, True]
employer    dtype=int64   shape=(3, 2) validity=[True, False, True]
            values [[140283828757300, 10], [0, -1], [140283828757332, 4]]
principal   dtype=int64   shape=(3,)   validity=None
            values [10005000, 25000, 123450]
```

Every array is read-only (`writeable=False`), so batch columns and single records type as the same
numba array and share a kernel specialisation. The Int32 column arrived as int64 without a polars
cast: the C code widens it as it copies. The Decimal arrived as its int64 mantissa at
`Currency`'s scale of 4.

## The conversion rules

`boundary/convert.py` holds one rule per declared type, and every way into a run goes through it: a frame column, a
record, an item of an `each`, a field of a `Struct[Item]` or `Columnar[Item]`, what a frame step or a Python step
returns, and a debug or experiment override. So one value has one answer, whichever way it arrives and whatever
engine runs.

| Declared | Stored as | Takes | Refuses |
|---|---|---|---|
| `float` | float64 | any number or bool | anything else |
| `int` | int64 | a whole number that fits int64, bool | `7.5`, NaN, `2**63`, anything else |
| `bool` | bool | any number or bool | anything else, `"False"` included |
| `Decimal[p, s]`, `Currency` | int64 at the scale | a Decimal, int, float or text, as the constructor does | bool, NaN, beyond int64, anything else |
| `str`, a `Literal` or enum of strings | Python object | text | anything else |
| `Text`, `bytes` | Python object, or spans | text, and `bytes` | anything else |
| `date`, `datetime`, `time`, `timedelta` | Python object | itself; a date and its midnight convert both ways | anything else |
| anything else | Python object | the value as it is | nothing |

The fields of a TypedDict or list that a Python step returns are checked and not converted (`check_output`), so a record
gives back what the step made. An amount's field takes an amount, an int or a float that its scale holds exactly, and its
frame column is a `Decimal(38, scale)`. Every reader of a TypedDict's fields in the engine goes through `item_schema`,
which looks through an alias, a generic one included, keeps an amount's scale, and names a type that is imported only
under `TYPE_CHECKING`. The schema that lets pydantic check an amount is given only to the adapters of this check and of a
request's dates (`amount_adapter`), so a param or a model of your own that holds one is still refused or takes only an
amount.

A step that returns what `np.where` or `np.select` makes of one row's values, an array of no dimensions, returns the
value in it. An array with a dimension is refused for a number when the step runs in Python; a kernel takes its first
element (`design_decisions/known-limitations.md`).

A value that is refused raises one of three errors, each naming what was declared and what arrived:

```text
ArrowKindError : input 'postal' is declared str but got int 71;
  convert it, or declare the type the data has
NotIntegralError : input 'n' (row 3) is declared int but got float 7.5: a float must be
  a whole number (7.0), and is never truncated; round it in a step, or declare the value float
OutOfRangeError : frame step p/s column 'n' (row 0) is declared int but got
  int 9223372036854775808, which does not fit an int64
```

`OutOfRangeError` is an `ArrowKindError` and an `OverflowError`. The row is left out when there is only one. The
polars engine hands a segment its rows in batches, so a row it names is counted within its batch.

`rule_for(annotation)` gives the `Rule` of a declared type. `array_of` is the one place a list of Python numbers
becomes an array, and `refuse` the one place an error is worded. Between them, `store` takes Python values and
`series_of` and `store_series` take a polars column, which is converted as a whole wherever polars can say which rows
do not fit; only a column of another kind (a float or text column of money) is judged value by value.

Three differences are intended:

- A step's own result is held to more than data is: a step declared `-> Currency` returns a `Currency`, a `Decimal` or
  an int, and never a float or text, because its author can write `Currency(x)`.
- A kernel's int arithmetic wraps at int64, where Python raises (`design_decisions/known-limitations.md`).
- A scorecard's text level also matches a number or a bool, so a column that only scorecards read has no rule. A step, a tree or a table
  that reads it as well is given text only.

### What the import reads natively

| Array | Read without a conversion | Converted first |
|---|---|---|
| float64 | Float64, Float32 | other numbers, Boolean |
| int64 | every integer width but UInt64 | floats, Boolean, UInt64 and 128-bit integers, Decimal; every column of a `Decimal` input |
| bool | Boolean | numbers |
| `(n, 2)` spans, for a `bytes` or `Text` input | String (exported as `string_view`) | Categorical, Enum |

`_schema_plan` decides this from the schema alone, and `cast_frame` converts the columns that need it with
`series_of`.

### Decimals

A `Decimal[p, s]` or `Currency` input is read as the int64 at the declared scale. A Decimal or integer column is cast
to `Decimal(38, s)` (polars rescales half-even, and an integer column is whole units) and then to its physical
integers. A float or text column goes through the constructor, value by value, as a record's value does: a few µs a
row, so cast a large one in polars first. The runner stores a `missing_as` fill on a Decimal input as its int64 too
(`stored_fill`).

### Codes and code tables

A `str` input does not enter a kernel. A step reading `str` runs in Python, and one reading `Text` gets spans (see
[kernel semantics](kernels.md) for the measurement behind that). A Categorical or Enum column is read as its strings.
The shim can still read a dictionary-encoded column as CODE indices (-1 for a null), but nothing in the engine
declares one. On the way out, a row node's `Literal` or `lookup(...)` output is an int64 index into a `CodeTable`
built once per kernel, decoded to Python values for `run(record)` and gathered into a polars column for `run()`
([compilation](compile.md) has the details).

## Inside the shim

The shim is about 400 lines of C99 over vendored nanoarrow, loaded with `ctypes`. Every value it
hands out comes from a nanoarrow field or accessor; nothing in it decodes an Arrow layout by hand.

- `sm_import_frame` pulls the schema and the first chunk from the `ArrowArrayStream`, initialises an
  `ArrowArrayView` from the schema and sets the array with `ArrowArrayViewSetArrayMinimal` (no
  buffer walk). A second chunk is an error; polars rechunks on export, so it does not happen today.
- `sm_resolve_all` fills one `SmColDesc` per declared column (validity and data pointers, the
  child view, the offset a sliced frame carries, the fill, the kind, the slot, the integer width
  and sign) and checks the Arrow storage type against the kind. A dictionary-encoded column is
  only CODE; Float and Double are F64; every integer and temporal storage type is I64 or CODE.
  It returns the first column that does not match, which `FrameView` turns into an `ArrowKindError`
  naming the column, the Arrow type and the kind.
- `sm_columns` reads every column of the batch, one column at a time, into one buffer. A null
  slot never has its value read: it gets its kind's default (NaN, 0, False, -1 for CODE).

<div class="diagram" markdown>
![The sm_columns buffer: a header of three int64 rows per column (null count, values offset, in-place address), then the F64, I64, STR, CODE and BOOL regions with n values per column, then one validity row of n bytes per column](../../../assets/diagrams/engine-boundary-buffer.svg)

*One allocation and one C call read a whole batch.*
</div>

### Borrowing instead of copying

With 4096 rows or more (`_BORROW_ROWS`), a column the kernel can read as it is (double as F64,
int64 as I64, int32 as CODE) and that has no nulls is not copied. Its numpy array is a read-only
view of the exported Arrow buffer, and the exported `ArrowArray` is moved (a bitwise move, which the
C data interface allows) into a small `_Export` owner that every such view holds. The buffer then
lives exactly as long as the last array reading it, whatever happens to the frame. Below 4096 rows
a copy is cheaper than wrapping:

```text
100 rows:  copied     (values.base is an ndarray)
5000 rows: borrowed   (values.base is a _Borrowed view)
```

The lifetime rule this depends on: anything that hands a raw
address to a kernel must stay reachable from a live Python object for the whole kernel call, and
nothing may rechunk, cast, slice or mutate the owning frame in between. `_Export` owns borrowed
columns; `ExtractedFrame.kernel_frame` keeps the frame string spans point into; a state keeps an
`alive` list beside each representation it builds and drops both when the values are written
again; `FrameView.release()` invalidates every span it handed out, which is why views are pooled
per thread and popped while in use.

### Strings

A STR column comes out of the same call as an `(n, 2)` int64 table of `(address, byte length)`
pairs into the frame's own string buffers, length -1 for a null. The bytes are never copied, only
the 16-byte pairs. `FrameView.arrow_type("employer")` names the Arrow type nanoarrow saw:
`'string_view'`, which is how polars exports a String.

The runner builds spans for a `Text` input with `spans()` in `run/representations.py`. Up to 32
values (one record's run) it encodes each value and points at that `bytes` object's own buffer,
which is cheaper than building a frame to export. Above that it exports the input frame's own
column when the state still holds it, or a new String Series for an override or a row subset.

### Nested columns

A `list<struct<...>>` column read as `Columnar[Item]` needs no rebuild: Arrow already stores it as
offsets plus one flat array per struct field. `read_nested` binds the column to a `FrameView`,
reads the list offsets (int32 or int64), windows each field to the items the batch's rows own (a
sliced frame keeps the whole child array), and returns the field arrays with per-row starts and
stops. A bit-packed bool field is unpacked, a narrower numeric field is widened, a nulled float
field becomes NaN where the item declares `float | None`, and a string field becomes spans. A null
list is a row with no items. A layout it cannot read returns `None`, and the caller builds the
arrays from the Python values instead; [compilation](compile.md) covers the 256-row threshold below
which it always does.

A `Struct[Item]` column is unnested (zero-copy: polars hands back the child Series) and each field
goes through `extract_frame` as an ordinary column. A record's dict, or one a step made, is read field by field
(`build_struct` in `compile/structs.py`). A step that runs in Python reads the dicts themselves, and `struct_rows` holds
their number fields to the same rules, so it sees `3.0`, not `3`, in a `float` field.

### Calling the shim from numba

Numba code calls the shim through function addresses passed in as `uint64` arguments
(`GET_STRING_ADDR`), never as captured constants. A captured symbol address would
make a disk-cached kernel uncacheable; an argument keeps it cacheable, which
`tests/pipeline/_engine/boundary/test_shim.py` checks with a second process. The `load_u8`, `load_i64` and
`load_f64` intrinsics in `decikit/types/numba_intrinsics.py`, which the span overloads, the tree walker, the
table matcher and the expression evaluator use to read memory at an address, follow the same rule.

## Building the shim

```mermaid
flowchart TD
    imp["first import of _arrow._shim"]:::engine --> key["key = sha256(CC, flags, machine,<br/>shim.c, nanoarrow.c, nanoarrow.h)"]:::engine
    key --> exists{"shim-key.so in<br/>the cache dir?"}:::engine
    exists -->|"yes"| load["ctypes.CDLL(path)<br/>declare argtypes and restype"]:::data
    exists -->|"no"| cc["$CC -O2 -fPIC -shared,<br/>namespaced nanoarrow,<br/>into a temp file"]:::engine
    cc -->|"exit 0"| rep["os.replace(tmp, path)<br/>atomic"]:::engine
    rep --> load
    cc -->|"no compiler, or a failed build"| err["ImportError naming platform,<br/>interpreter and cause"]:::error
    load -->|"OSError"| err
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef data fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
    classDef error fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.5px;
```

The shim is a plain shared library, not a CPython extension, compiled on first import with `$CC`
(default `cc`) into `$XDG_CACHE_HOME/decikit/arrow-shim/` (default `~/.cache/decikit/arrow-shim/`).
The file name carries the first 16 hex digits of a sha256 over the compiler, the flags, the machine
and the bytes of the C sources and header, so an edit can never load a stale build. The write goes
to a temp file and `os.replace`, so two processes importing at once never load a half-written file.
nanoarrow is compiled with `NANOARROW_NAMESPACE=DecikitArrow`, so every exported symbol is `sm_*` or
`DecikitArrow*`, and another nanoarrow in the process (pyarrow, adbc) cannot interpose on it.

`diagnose()` reports what is installed and never raises:

```text
{
 "shim": "loaded",
 "nanoarrow": "0.9.0",
 "vendor_pin": "nanoarrow 0.9.0 (apache-arrow-nanoarrow-0.9.0.tar.gz,
                released 2026-07-31)",
 "extension": "/home/sholto/.cache/decikit/arrow-shim/shim-6576b11e908bd9df.so"
}
```

There is no pure-Python path for the boundary. A machine without a C compiler gets one
`ImportError`: `decikit's compiled Arrow shim could not be loaded on <platform> / <interpreter>
(<machine>): <cause>. There is no pure-Python path for the data boundary. Install a C compiler (set
CC to choose one) so the shim is built on first import.` Nothing is re-exported from
`decikit.pipeline._engine.boundary`, so importing the package does not build the shim; `extract`,
`view` and `kernels` need it, while `plan`, `intrinsics` and `diagnose()` do not.

The build explains the choice. The package builds with hatchling, which has no
C-extension support, and a build on first import needs only a compiler, not the CPython headers
(the system Python on the development machine has none). A deployment image with a read-only home
or no compiler has to import the boundary once at image build time, or ship a prebuilt wheel;
Windows (MSVC) is not supported by the first-import build. Old builds are not removed from the
cache directory: each source change leaves one `.so` of about 86 KB behind.

The vendored sources are pinned: `vendor/VERSION` names the release and its sha512, and
`vendor/SHA512SUMS` lists each kept file, which `tests/pipeline/_engine/boundary/test_shim.py` checks against the
files and the header's version.

## One record: `run(record)`

```mermaid
sequenceDiagram
    participant C as caller
    participant X as Executable.run
    participant S as State (n = 1)
    participant R as runner
    participant K as kernels
    C->>X: run(record dict, params)
    X->>S: State(plan, empty frame, 1)
    X->>S: load_record per dtype group
    Note over S: one read-only array per dtype,<br/>a one-row view per input,<br/>Decimals as int64 mantissas
    opt the pipeline has a frame step
        X->>S: state.frame = record_frame(state, record, amounts)
    end
    X->>R: iterate(plan, state, params)
    R->>K: unit.run (spans for Text from<br/>each value's own bytes)
    K-->>R: one-row outputs
    R-->>X: state holds every output
    X-->>C: dict: inputs not dropped, plus outputs<br/>(Decimals boxed, structs as dicts)
```

A record is loaded the same way whether or not the pipeline has a frame step; only a frame step makes
`Executable` build a one-row polars frame (`record_frame`). That frame holds the values as they were sent, not as they
were loaded, so a frame step sees of a record what it sees of the record's one-row frame: `12` for a `float` input is an
Int64 there. An amount is the exception, because a record may spell one as text: it is in a column of its declared
scale. `input_groups` groups the
plan's input versions by dtype once, at bind time, each with its rule. Per call, `load_record` holds the
record's values to those rules and writes each group into one array, marks it read-only like a frame column (so one kernel
specialisation serves both paths) and gives each input a one-row view of it; a `None` becomes a
zero with a false validity bit. A group of plain numbers has no rule to ask, so numpy converts it in
one call. Inputs the kernel does not type (a `Text`, a date, a list) go into one object array, element
by element. The way in and out of one record is in `run/records.py`. The output dict
starts from the record's own keys, minus dropped ones, and adds each output: `None` where its
validity is false, a boxed `Decimal`, or a dict for a struct record.

Building one `np.array` per input cost about 8 µs of a 36 µs call, hence the per-dtype
array. On the flagship pipeline, a 30.4 µs `run(record)` splits into
1.17 µs to make the state, 6.68 µs to load the record, 1.54 µs to look up the params bundle,
18.9 µs in the runner around a 2.1 µs kernel, and 2.28 µs for the output dict.

For the same record, `run()` on a one-row frame goes through the Arrow export and builds an output
frame. On a two-step pipeline in this run, fused mode, p50 of 3,000 calls after 500 warm-up calls:

```text
run(record) p50 33.3 us; run(one-row frame) p50 125.5 us
```

## Measured

The table records the change from a per-row gather (one C call per row
through a numba loop, then a copy of every column) to the column-at-a-time read described here,
fused mode, on a loaded machine where p99 and 1M times moved by up to 50% between runs:

| Pipeline | Boundary | run, 1 row | run, 100k rows | run, 1M rows |
|---|---|---|---|---|
| flagship | per-row gather | 225 µs | 5.8 ms | 231 ms |
| flagship | column at a time | 122 µs | 0.73 ms | 5.7 ms |
| 127-node tree | per-row gather | 480 µs | 38.5 ms | 1140 ms |
| 127-node tree | column at a time | 239 µs | 22.6 ms | 227 ms |
| string-gated tree | per-row gather | 531 µs | 51.6 ms | 944 ms |
| string-gated tree | column at a time | 292 µs | 32.4 ms | 360 ms |

Before the change, a one-row flagship run spent 105 µs in `State.from_frame`; afterwards about
60 µs, of which the polars export itself (`get_schema` and `get_next`) was about 10 µs. Whether an Arrow request body could reach a kernel with no copy was
measured too: polars
copies on `read_ipc_stream` before the decider toolkit sees anything, and at one row the copy that remains is a
few dozen bytes. The codec was worth about 2 µs of a 39.4 µs request, so requests stay JSON and go
through `run(record)`.

## Debugging the boundary

- `rule_for(annotation)` in `boundary/convert.py` shows what a declared type takes and how it is stored, and
  `store_series(column, rule, lambda i: f"row {i}")` converts one column or raises naming the row.
- `FrameView(FramePlan(...)).bind(df).arrow_type(name)` shows the Arrow type nanoarrow saw, and
  `child_view(name)` the `ArrowArrayView` the `sm_view_*` accessors read.
- `decikit.pipeline._engine.boundary._arrow.diagnose()` shows whether the shim loaded, from which file, and
  the vendored nanoarrow pin.
- A column that is wrong only on a sliced or multi-chunk frame points at offsets: the shim reads
  each child's own offset, and `tests/pipeline/_engine/boundary/test_boundary_extract.py` pins that fresh, sliced
  and multi-chunk frames extract identically.
