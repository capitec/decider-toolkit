# Kernel semantics

A step gives the same answer in `interpreted`, `stepped` and `fused` mode except where numba computes differently, and
the same answer in `run` on a frame or a record. Plain numba differs in the most common places: it rounds halves differently
from CPython, computes `x ** n` by repeated squaring, has no fixed-point decimal and types a string as its own unicode
object. Kernel semantics is the set of numba types and overloads that close those gaps, plus the
rules for nulls that every runner applies the same way. It does not try to copy all of Python. What still differs is listed in
the guide, under [What a kernel answers differently](../../guides/pipeline/compile-and-fallback.md#what-a-kernel-answers-differently). It lives in
`decikit/types/`: the `_numba.py` and `_operators.py` files of each value type, and `numba_intrinsics.py`.

How steps become kernels is on [compilation](compile.md). How cached machine code is invalidated
when these overloads change is on [the compile cache](cache.md). The user side of the same
material, with runnable examples, is in [types and money](../../guides/pipeline/types-and-money.md).

## The overload registry

`decikit/types/_numba.py` imports three `_operators` modules for their side effects. Each registers numba
overloads with `target="cpu"`, which outrank numba's generic builtins for the same operator:

| Module | Registers |
|---|---|
| `types/_operators.py` | `int`, `math.floor`, `math.ceil`, `math.trunc` and one-argument `round` on a float, which raise where CPython does; `n ** k` and `n **= k` on two ints; the builtin `pow` and `math.pow` with an int exponent |
| `types/decimal/_operators.py` | every operator, `abs`, `min`, `max`, `float`, `int`, `bool`, the `Decimal(...)` and `Currency(...)` constructors, `.raw`, and `decimal.round` on `DecimalType`; also `round(x, n)` and `x ** n` on a float |
| `types/text/_operators.py` | `==`, `!=`, `len`, `in`, `startswith`, `endswith` and `[]` on `SpanType` |
| `types/_optional.py` | `==`, `!=`, `is`, `is not`, `in`, `not` and `bool` on an `Optional`, and `-` on an optional bool ([below](#nulls-the-same-in-every-mode)); the decimal and text modules import it, because it has to be registered before them |

It also imports `types/_refused.py`, whose overloads give no answer of their own ([below](#what-a-kernel-refuses)).

`compile/njit.py` imports `decikit.types._numba` before it compiles anything, so the overloads are in place
for the first step. They are global to the process: once `decikit.pipeline._engine.compile` is imported, a
plain `@njit` function written outside any pipeline gets them too. Every overload is keyed on its
own type (`DecimalType`, `SpanType`, `Optional`) or on float operands, so plain int arithmetic, tuples and
arrays keep numba's own behaviour.

The same import computes `SALT`, a sha256 over the bytes of every `.py` file under `decikit/types/` (`_FILES`):
the overloads and intrinsics, and the jitted bodies a type's own module holds, such as the `@register_jitable`
functions in `decimal/__init__.py`. The file list is found by walking, so a new type's files are covered without anyone
listing them, and `tests/test_conventions.py` fails if a numba overload, intrinsic, jitable helper or type registration
lands in a file outside it. `SALT` is the package version, a dash and that sha256. A sample (the hash changes with the
code), then `_FILES`:

```text
0.3.2.dev357+g26aca31a-71b6c6f43a5d4e140e51999e89f740149a99a5aed1f5b1a54bf30d2015653f4e
decikit/types/__init__.py
decikit/types/_numba.py
decikit/types/_operators.py
decikit/types/_optional.py
decikit/types/_refused.py
decikit/types/_serde/__init__.py
decikit/types/_serde/frame.py
decikit/types/_serde/schema.py
decikit/types/bins.py
decikit/types/data_frame.py
decikit/types/decimal/__init__.py
decikit/types/decimal/_numba.py
decikit/types/decimal/_operators.py
decikit/types/measures.py
decikit/types/nested.py
decikit/types/numba_intrinsics.py
decikit/types/text/__init__.py
decikit/types/text/_numba.py
decikit/types/text/_operators.py
decikit/types/variables.py
```

numba's disk cache keys a step by the step's own bytecode, so an edit to an overload would
otherwise keep serving the machine code compiled against the old one. `SALT` goes into every disk
cache index key, and [the cache page](cache.md) shows where.

```mermaid
flowchart TD
    files["every .py file<br/>under decikit/types/"]:::foundation --> imp["import decikit.types._numba"]:::engine
    imp --> reg["@overload(..., target='cpu')<br/>registered process-wide"]:::engine
    imp --> salt["SALT = sha256(file bytes)"]:::engine
    reg --> step["every njit step and kernel<br/>compiled afterwards"]:::engine
    salt --> key["disk cache index key<br/>(signature, target, SALT, fingerprint, options)"]:::engine
    key --> hit{"same SALT?"}:::engine
    hit -->|"yes"| load["load machine code"]:::data
    hit -->|"no"| recompile["recompile against<br/>the new overloads"]:::error
    classDef foundation fill:#f3f4f6,stroke:#6b7280,color:#1f2937,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef data fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
    classDef error fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.5px;
```

## What a kernel refuses

numba compiles some constructs to a plainly wrong answer, such as `12.9 in {12, 24}`, which it finds True. No overload
gives these Python's answer in a few lines, so `decikit/types/_refused.py` holds a table that refuses them: an operator, the
operand types that go wrong, and what to write instead. The
[guide](../../guides/pipeline/compile-and-fallback.md#what-a-kernel-gets-wrong) lists the constructs. A refused step
runs in Python, where the answer is right, and the text goes into its FallbackWarning or `StrictCompileError`:

```text
p/standard_term runs in Python, row by row: NotCompiled: a number looked up in a set or dict of ints or bools is cut
to that type first, so 12.9 is found in {12, 24}: write the members as floats, `x in {12.0, 24.0}`
```

Each row is a numba overload that raises for the wrong types and returns nothing for the others, so numba goes on to
the implementation it would have used. Two facts about numba make it work:

- After a `NumbaError` from an overload numba tries the next implementation, here the wrong one. Any other exception
  stops the compile. `NotCompiled` is an `UnsupportedBytecodeError`, which is not a `NumbaError` and which decikit
  already treats as "run in Python", at a kernel's first launch too.
- An overload can belong to a target. The rows belong to `Step`, a kind of CPU, and `jit(fn)` compiles a step or a
  `@helper` with `StepCompiler`, which is numba's own pipeline set to that target. A user's own `@njit` function is
  compiled for the plain CPU and keeps numba's answers on every engine, including when a step calls it. Only
  `@njit(inline="always")` is not left alone, as numba pastes its body into the step.

While it lowers a step, numba compiles small functions of its own with a copy of the step's target: `~mask` on an array
becomes a function of one bool. `StepCompiler` sets each copy back to the plain CPU, so the rows see only the step.

There is no syntax tree or IR analysis: a row sees operand types and nothing else. So it also refuses steps that
were right, such as a float that is always whole looked up among ints (the guide lists them), and it cannot see into a
lambda that numba compiles on its own (`design_decisions/known-limitations.md` lists the gaps). numba documents none of
this, so `tests/pipeline/_engine/compile/test_refused.py` has to pass on every numba upgrade.

To add a construct, add one `_refuse(operator, wrong_types, write_instead)` call and a case in that test. A difference of
rounding or range does not belong in the table: it goes in the guide's list of what a kernel answers differently.

## Floats

### `round(x, n)`

CPython rounds the exact value of the double, and goes half to even only on an exact tie. numba
rounds the scaled float, and `2.675 * 100` is `267.5` in floating point, so it rounds up. In a
process with only numba imported:

```text
plain numba round(2.675, 2) = 2.68   CPython: 2.67
plain numba round(0.125, 2) = 0.12   CPython: 0.12
```

With `decikit.types._numba` imported (`compile/njit.py` does it), the same `@njit` function prints `2.67`. The overload calls
`decimal.round(x, n, Rounding.HALF_EVEN)`, which is `round_float` in `decikit/types/decimal/__init__.py`, one
`@register_jitable` body that runs in Python and in a kernel. It splits `x * 10**n` into a double
and its exact error with Dekker's two-product (no fused multiply-add needed), then decides the
rounding from both parts. Negative `n` rounds to tens and hundreds; NaN and infinities pass
through; the sign of zero is kept; past 2**53 a double is already whole. Above 22 digits `10**n`
is not exact, and the code falls back to float scaling (a `ponytail:` comment in the source marks
that limit). The overload takes a float `x`. With an int `x` and digits, numba's own `round` runs: it scales the int as a
float, so `round(432109876543211, 2)` is `432109876543211.06`.

`decimal.round(x, n, mode)` exposes the same function with `HALF_UP` (the default),
`HALF_EVEN` and `DOWN`. The mode is an int, so one compiled step serves every mode.
`tests/pipeline/_engine/compile/test_cpython_math.py` and `tests/types/test_decimal.py` compare it against the
standard library `decimal` on the exact double, for ties, random values and values near 2**53.

### `x ** n`

numba computes a float to an int power by repeated squaring, which drifts a few ULP from the libm
`pow` CPython calls. The overload turns it into `x ** float(n)`, which is `pow`. The builtin `pow(x, n)` and
`math.pow(x, n)` are separate numba functions with the same drift, so each has its own overload. Theirs raises
`ZeroDivisionError` on zero with a negative `n`, as numba's do, where `**` gives `inf`. Over 100,000 random
`(1 + rate) ** months` with `rate` in [0, 0.03] and `months` in [2, 360]:

```text
plain numba:          pow differs on 97309 of 100000
                      e.g. rate 0.00765..., months 255: 6.985595589299698 vs 6.985595589299625
decikit's overloads:  pow differs on 0 of 100000
```

LLVM still folds a literal `x ** 2` into `x * x`, which can miss `pow` by an ULP (noted in the
source). `fastmath` stays off for the same reason: with it on, results stop matching Python bit
for bit (see [compilation](compile.md)).

### Division by zero

A kernel raises `ZeroDivisionError` on `x / 0.0`, as Python does; the generated code tests the
divisor before dividing (the LLVM listing on [compilation](compile.md) shows the test). The
interpreted runner and the Python fallback pass each column through `.tolist()`, so a step sees a
Python `float`; a numpy scalar would warn and return `inf`.

Other float math that CPython refuses is not tested: `math.log(0.0)`, `math.sqrt(-1.0)`,
`math.exp(1000.0)` and `0.0 ** -2` keep libm's `-inf`, `nan` or `inf` in a kernel, where interpreted
mode raises. A check on every such call measured no
single-record cost but 18 to 23% more time on a two-million-row frame of a float-heavy step, and it
would turn a value some formulas rely on (`exp` overflowing in a logistic) into an error.

## Integers

An `int` is an int64 in every mode, and a kernel wraps on overflow without an error, except in
`n ** k` and `pow(n, k)`: an int power past int64 raises `OverflowError`, and a negative `k` raises `ValueError`. Interpreted
mode computes with a Python int and fails when it stores a result that does not fit:

```python
def wrapped(cents: int) -> int:
    return cents * 4_000_000_000

flow(wrapped, name="w").compile("fused").run({"cents": 10_000_000_000})
flow(wrapped, name="w").compile("interpreted").run({"cents": 10_000_000_000})
```

```text
{'cents': 10000000000, 'wrapped': 3106511852580896768}
OverflowError: Python int too large to convert to C long
```

The true product is 40,000,000,000,000,000,000; int64 keeps its low 64 bits. The modes also disagree
where an int past 2**53 meets a float: a kernel compares it with a float, divides it with `/` and applies
`round(n, k)` to it as a float64, so `2**53 + 1 > 9007199254740992.0` is False there. The `int64_overflow` check (DCD101, see
[checks](../../guides/pipeline/checks.md)) flags the products that can overflow. A sum-of-squares accumulator over loan amounts in cents wrapped at 2,667 rows,
which is why running totals that can grow accumulate in float64, exact to 2**53.

## Array indexes

A `Columnar[Item]` field, a `param_table` column and a numpy array a step reads or makes are numpy arrays, and
numba does not check an index into one by default: past the end it reads or writes whatever memory is there, for
a `Columnar` field the next row's items. `jit(fn)` compiles a step or a `@helper` with `boundscheck=True`, so
`items.price[0]` on an empty list raises `IndexError` in every mode. The kernel around the steps stays unchecked,
as it only indexes its own columns by row. A user's own `@njit` function keeps the option it was given.
A few forms stay unchecked, such as an index in a lambda given to `sorted`: see `design_decisions/known-limitations.md`.

## Decimal and Currency

Money in a float drifts (`0.1 + 0.2` is not `0.3`). `Decimal` is a fixed-point number: an int64
`raw` count of `10**-scale` units, with a scale from 0 to 18 and an optional display `units`
string. `Currency` is a `Decimal` of scale 4 (`Decimal[19, 4]`, up to 922,337,203,685,477.5807),
built from a float, a str, or exactly as `Currency(major, minor)`. Annotations carry precision and
scale for the tools: `Decimal[18, 2]`, `Currency["R"]`.

### In a kernel

`DecimalType(scale)` is a numba type with an int64 data model. It is keyed by scale alone, so a
`Currency` and a `Decimal[19, 4]` share one compiled signature, and `units` never reaches a kernel
or a cache key. Columns, params bundles and stored outputs stay plain int64; the `DEC` source tag
types an int64 as `decimal[scale]` at the kernel's edge. The reason is measured: a
Python `Decimal` crossing the dispatcher costs 3.5 µs against 0.3 µs for an int, and 14 to 21 µs
inside a 2-tuple (the shape of a params bundle) against 0.4 to 0.6 µs.

Typing rules:

- `unify` takes the larger scale, so `x if c else y` over scales 2 and 4 is `decimal[4]`, and an int
  unifies with a decimal, so `total = 0; for ...: total += d` types as a decimal.
- A cast to a larger scale multiplies by the power of ten; a cast from an int is whole units.
- `store_as` turns a returned value into the int64 at the output's declared scale: a coarser
  decimal divides and rounds half-even, an int is whole units, an optional stays optional.

### Operators

| Expression | Result | How |
|---|---|---|
| `a + b`, `a - b` | larger scale | scale the smaller up, then int64 add (exact, wraps) |
| `a + 1`, `1 - a` | `a`'s scale | an int is whole units |
| `a * b` | larger scale | exact 128-bit product divided by `10**min(sa, sb)`, half-even |
| `a / b` | larger scale | 128-bit long division in chunks of 19 digits, half-even; `ZeroDivisionError` on zero |
| `a * 0.0175`, `a / 1.5` | `a`'s scale | `rint(float(raw) * f)`, half-even; raises where the result is NaN, infinite or outside int64 |
| `a < b`, `==` (any scales, ints) | `bool` | exact, compared in 128 bits |
| `a < 2.6` | `bool` | `float(raw) / 10**s` against the float, the same expression in Python |
| `-a`, `abs(a)`, `min`, `max` | decimal | `min` and `max` align scales |
| `float(a)`, `int(a)`, `bool(a)` | number | `int` truncates toward zero |
| `a + 1.5`, `1.5 / a`, `a // b`, `a % b`, `a ** n`, `round(a, n)` | error | a `TypingError` naming the operands, with advice |
| `Decimal(n, scale)`, `Currency(major, minor)` | decimal | int arguments, a literal scale |
| `decimal.round(a, digits, mode)` | `a`'s scale | zeroes the places below `digits` under the mode |

<div class="diagram" markdown>
![A Currency 1000.50 (raw 10005000 at scale 4) times 0.0175 (raw 175): the exact 128-bit product 1750875000 divided by 10 to the 4 leaves 175087 remainder 5000, a tie that rounds to even, giving 17.5088; and 2.50 at scale 2 plus 0.0175 scales 250 up to 25000 and adds 175, giving 2.5175 at scale 4](../../../assets/diagrams/engine-decimal-ops.svg)

*Two operations traced through the raw int64 values.*
</div>

The 128-bit work is hand-rolled in uint64 (`_mul64`, `_divlu`, a two-digit Knuth division):
LLVM's i128 division calls `__udivti3`, which aborts the process with a missing-symbol error that
nothing can catch. `tests/pipeline/_engine/compile/test_decimal_kernel_typing.py` pins that no division helper ever
emits it. The cost was measured at 6.0 ns for a 128-bit multiply and divide whose
product fits 64 bits and 21 ns for wide operands, against 2.3 ns for a plain int64 multiply and
floor divide (which rounds wrongly).

Both sides compute the same value. A fee and a three-way split, in both modes:

```python
def fee(amount: Currency, rate: float = param(0.0175)) -> Currency:
    return amount * rate

def split(amount: Currency) -> Currency:
    return amount / 3
```

```text
interpreted {'amount': '100.00', 'fee': Currency('1.7500'), 'split': Currency('33.3333')}
fused       {'amount': '100.00', 'fee': Currency('1.7500'), 'split': Currency('33.3333')}
interpreted {'amount': '0.5', 'fee': Currency('0.0088'), 'split': Currency('0.1667')}
fused       {'amount': '0.5', 'fee': Currency('0.0088'), 'split': Currency('0.1667')}
```

The one place they differ is overflow with no float involved. A Python `Decimal` raises when a result leaves int64; a
kernel wraps:

```text
fused:       {'amount': 4611686018427387904, 'big': Decimal('-9223372036854775808')}
interpreted: OverflowError: 9223372036854775808 does not fit a Decimal's int64;
             a compiled step wraps instead, unless a float is involved
```

A mix the table calls an error makes numba refuse the step. It then runs in Python with a
`FallbackWarning`, where the Python class raises its own error (`TypeError: unsupported operand
type(s) for +: 'Currency' and 'float'` for `amount + 1.5`), so the spelling fails in every mode.
The reason `exe.fallbacks()` reports is numba's full candidate listing, with the decider toolkit line
(`decimal[4] + float64 is not defined for a Decimal: an int counts as whole units, a float is not
allowed`) in the middle of it.

## Text: string spans

A `Text` input is a string read in place. In a kernel its value is a `SpanType`: the
`(address, byte length)` of its UTF-8 bytes in Arrow memory, 16 bytes, with length -1 for a null.
It has its own numba type for two reasons, both written down in `decikit/types/text/_numba.py`. Overloading `==` on the
bare `UniTuple(int64, 2)` would capture every unrelated pair of ints in a step, so `(1, 2) == (1, 2)`
would answer False. And numba rewrites `len(t)` on a tuple argument to the constant 2 before type
inference, where no overload can reach it.

The overloads in `decikit/types/text/_operators.py`:

- `==` and `!=` compare byte for byte with `load_u8`. A literal is lowered as one constant byte
  array; a span compares against another span, a module-level `str` constant or a `str` param.
  A string built at run time is a `TypingError`: compare against a literal, a module-level
  constant or a `param()`.
- `len` counts code points (bytes that are not UTF-8 continuation bytes), as CPython does. A null
  reads as length 0 through `len`, because `len` may not be negative outside a kernel; the byte
  length -1 stays in `span[1]`.
- `startswith`, `endswith` and `in` match bytes against a literal or another span.
- A null equals nothing, not even another null, and holds no prefix, suffix or part, as a NaN
  feature does.
- `kept = name if known else None` makes `kept` an optional span. `==` and `!=` answer on it as in Python, and
  a step that looks it up in several strings (`kept in ("GOV", "BANK")`) runs in Python.

Outside a kernel the same column is a `SpanArray` (a numpy view with the `SPAN_DTYPE` record
`(address, length)`), whose elements read back as `decikit.types.Text` objects. `Text` answers the same
operations in Python, so the Python fallback and interpreted mode agree with the kernel:

```python
def government(employer: Text | None) -> bool:
    return employer.startswith("GOV") or "DEPT" in employer

def name_len(employer: Text | None) -> int:
    return len(employer)

df = pl.DataFrame({"employer": ["GOV HEALTH", "ácme", None, "TRANSPORT DEPT"]})
```

```text
interpreted [True, False, False, True] [10, 4, 0, 14]
stepped     [True, False, False, True] [10, 4, 0, 14]
fused       [True, False, False, True] [10, 4, 0, 14]
```

`"ácme"` is five bytes and four code points. When a node reads a span, each of its `str` params
reaches the kernel as a span of the param's UTF-8 bytes too; the stepped runner converts those once
per params document and node and keeps the buffers alive beside the converted bundle. A semantic
`str` input never enters a kernel and runs in Python (see [the compile
cache](cache.md) for how that is reported). The earlier int32 code representation for strings was removed because spans were 3x faster in a batch at 4
distinct values and 6 to 7x at 100,000, while codes needed a process-wide table that never forgot
a string and numbered values differently per worker.

## Nested values

`Struct[Item]` and `Columnar[Item]` (in `decikit/types/nested.py`) carry list and struct columns into
a kernel in shapes numba reads without Python objects.

<div class="diagram" markdown>
![Three layouts: a Text span as an address and a byte length pointing into Arrow string data; a Struct of Applicant as one 16-byte aligned record per row with income at offset 0 and age at offset 8; a Columnar of Account as lo and hi arrays per row plus one flat array per field, where row 0 owns items 0 to 2 and row 1 owns none](../../../assets/diagrams/engine-value-layouts.svg)

*The three compiled value shapes that are not a single number.*
</div>

- A `Struct[Item]` input is a numpy record array, one record per row, with an aligned dtype built
  from the item's fields. Fields are `float`, `int` or `bool`. A record has no per-field
  validity, so the input must be REQUIRED, and a null field raises `MissingInputError` naming
  `applicant.income`. An output is a tuple of fields packed into a record (see [compilation](compile.md)).
- A `Columnar[Item]` input is a struct of arrays: `items.price` is one array of every item's price
  for this row, read by position `items.price[j]`, and `len(items.price)` is the item count. Fields
  may be `float`, `int`, `bool`, `str` (a span), `float | None` (a null reads as NaN) or
  `str | None` (a null span). A null in any other field raises a `ValueError` of the form
  `'<field>' is null in item <k> of row <r>; a Columnar[Item] field cannot hold a null`. A field that
  is itself a list or struct is refused at bind time; the plain `list[dict]` or `dict`
  annotation runs in Python instead.
- A `Columnar[Item]` output drains into a `Sink`: a float64 buffer of `(rows, fields)` plus an int64 twin that every
  item schema shares: a float field reads the first, bool and int fields the second (exact beyond 2**53).

A record can also carry a span field, with a
`types.Record` subclass that numba 0.67 tolerates, but the shared-array kernel path made ragged
flat arrays the cheaper shape, so struct fields remain numeric.

## Nulls, the same in every mode

Every input has a null policy, set by its declaration, and every runner applies it the same way:

- `income: float` is REQUIRED: a null or absent column raises `MissingInputError` before any step
  runs.
- `income: float = missing_as(0.0)` is MISSING_AS: the step sees the fill, written by the driver.
- `bonus: float | None` is OPTIONAL: the step sees `None`, which in a kernel is a numba `Optional`
  built from a validity mask.

Inside the step that `None` behaves as it does in Python: it equals only `None`, `flag is True` is false,
`not flag` is true, `if flag:` takes the else arm, and `grade in (1, 2)` is false. `grade < 3` and `grade + 1`
on it raise `TypeError`, as in Python. numba alone unwraps an optional for all of these, so a `None` raises
in each, and makes `flag is True` a constant false; `types/_optional.py` holds the overloads that answer instead.

A REQUIRED null gives the same error in `interpreted`, `stepped` and `fused` mode (checked on
all three), naming the input, the step path and the row count:

```text
MissingInputError: input 'employer' of step 't/government' is required but column
'employer' has 1 null row(s) of 4. Fix the data, or declare
`employer: T = missing_as(fill)` or `employer: T | None`.
```

An output declared `T | None` may be `None`. A kernel stores it as `T`'s dtype (so `int | None` is
int64) plus a validity mask, and the compiler splits a fused run before any later step of that
run that reads it, so the driver applies the reader's policy between the two kernels. A step
returning `None` writes a null in interpreted mode too.

```python
def bonus_or_zero(bonus: float | None) -> float:
    return 0.0 if bonus is None else bonus

def maybe(income: float) -> float | None:
    return None if income < 1000.0 else income * 0.1

def uses_maybe(maybe: float | None) -> float:
    return -1.0 if maybe is None else maybe
```

```text
interpreted [100.0, 0.0] [-1.0, 500.0]
stepped     [100.0, 0.0] [-1.0, 500.0]
fused       [100.0, 0.0] [-1.0, 500.0]
```

```mermaid
flowchart TD
    col["column value on row i"]:::data --> isnull{"null?"}:::engine
    isnull -->|"no"| val["the value"]:::data
    isnull -->|"yes"| pol{"reader's policy"}:::engine
    pol -->|"REQUIRED"| err["MissingInputError<br/>input, step path, row count"]:::error
    pol -->|"MISSING_AS"| fill["the declared fill"]:::data
    pol -->|"OPTIONAL"| none["None<br/>(Optional from the mask)"]:::data
    val --> step["step body"]:::authoring
    fill --> step
    none --> step
    step --> out["returns None for an<br/>output declared T or None"]:::authoring
    out --> mask["value 0 plus<br/>validity False"]:::data
    mask --> split["fused run splits before<br/>the next reader"]:::engine
    classDef authoring fill:#fff1e0,stroke:#f57c00,color:#7c2d00,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef data fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
    classDef error fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.5px;
```

A few kinds have their own null forms: a null `Text` is a span of length -1 and needs no mask; a
null `Columnar[...]` list is a row with no items, so `missing_as([])` is the only fill it accepts;
a struct input has no null form at all. Inside a packed branch or loop, a value the kernel only
copies has no validity, so a null in it sends that launch down the unpacked path (see
[compilation](compile.md)).

## How it fails

- A typing error inside a step (a decimal mixed with a float, a span compared with a string built
  at run time, `//` on a decimal) is one of numba's compile errors: the step runs in Python with a
  `FallbackWarning`, or raises under `FusedEngine(strict_compile=True)`. [The compile cache](cache.md)
  covers the decision.
- Overflow is silent in a kernel. Checks flag the risky products; tests should include large
  principals and `.xx5` ties, which random sampling rarely reaches (the wrap point was found by
  binary search).
- An edit to an overload changes `SALT`, so every user step misses the disk cache once and is
  recompiled against the new code.

## Extending

A new overload goes in the `_operators.py` of its type under `decikit/types/`, keyed on its own numba type so it captures
nothing else, with a `@register_jitable` body shared with the Python side where possible. Any `.py` file under
`decikit/types/` is in `SALT` without further work. Add a test that runs the operation in every mode and compares
with the Python answer over an edge corpus, as `tests/pipeline/_engine/compile/test_decimal_kernels.py` does for
decimals.
