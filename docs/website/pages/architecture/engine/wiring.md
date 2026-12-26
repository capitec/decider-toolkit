# Wiring

An [IR](ir.md) node names what it reads and writes, but a name alone is ambiguous. In a waterfall, `term_cap` is
written three times and each reader wants the latest write before it. In a branch, `limit` is written once per arm
and the step after the branch wants whichever arm each row took. Wiring settles this before anything runs:
`resolve(ir)` binds every read to one `NodeVersion`, a single written value of a name, and checks the result.
The output is a `Plan`, which every [runner](runners.md) and the [compiler](compile.md) execute.

The code lives in `decikit/pipeline/_engine/wiring/`:

| File | Holds |
|---|---|
| `resolve.py` | `resolve`, the `_Resolver` walk and its `_Scope`, every wiring error |
| `typed.py` | `check_types`: every value has one declared type, and a read has its writer's |
| `plan.py` | `NodeVersion`, `Call`, `Sequence`, `Branch` and `Merge`, `Loop` and `Carry`, `ScatterGather`, `Plan` |

## The rule

Written order is execution order. The resolver walks the IR once, depth first, the same order a runner runs it:

- A node reads the latest version of each name in its scope.
- Every write makes a new version. Nothing is overwritten, so every version stays readable by `name@path`.
- A name nothing has produced yet is a pipeline input column, unless it looks like a typo of a name produced earlier.
- A name read as an input column must not be written by a later node (a forward reference).
- Branch arms, branch conditions and loop bodies are scopes: only `modifies` and `carries` leave them.
- Every value has one declared type, and a read has its writer's type.

`tests/fuzz/reference.py` states these rules, and those of `emit`, `drop` and `relabel`, as a small runnable model;
random pipelines check that every engine agrees with it.

## The Plan, on the example

For the credit pipeline from the [engine overview](index.md), `resolve(credit)` gives ten versions and five calls:

```text
versions:
  v0  net_income         producer=None
  v1  expenses           producer=None
  v2  disposable_income  producer=credit/disposable_income
  v3  employment_type    producer=None
  v4  salaried           producer=credit/by_employment/salaried
  v5  limit              producer=credit/by_employment/salaried_limit
  v6  limit              producer=credit/by_employment/other_limit
  v7  limit              producer=credit/by_employment
  v8  instalment         producer=None
  v9  affordable         producer=credit/affordable
calls:
  #0 credit/disposable_income             reads=(v0, v1) writes=(v2)
  #1 credit/by_employment/salaried        reads=(v3)     writes=(v4)
  #2 credit/by_employment/salaried_limit  reads=(v2)     writes=(v5)
  #3 credit/by_employment/other_limit     reads=(v2)     writes=(v6)
  #4 credit/affordable                    reads=(v2, v8) writes=(v9)
inputs: ['net_income', 'expenses', 'employment_type', 'instalment']
outputs: {'net_income': 'v0', 'expenses': 'v1', 'employment_type': 'v3',
          'instalment': 'v8', 'limit': 'v7', 'affordable': 'v9'}
chains: {'disposable_income': ['v2'], 'salaried': ['v4'],
         'limit': ['v5', 'v6', 'v7'], 'affordable': ['v9']}
merge limit v7 prior None arms ['v5', 'v6']
```

<div class="diagram" markdown>
![A grid of names against calls: each call column shows the version it writes as a filled pill and the versions it reads as rings; the branch scope covers the condition, both arms and the merge](../../../assets/diagrams/engine-wiring-versions.svg)

*Every version of every name, by the call that writes it. `limit` has three versions: one per arm and the merge.*
</div>

`v7` is produced by the branch itself. It is the only version of `limit` visible after the branch, and it is what
`affordable` would read and what the output holds. `v5` and `v6` stay in `chains`, so
`emit("limit@by_employment/salaried_limit")` can still put one of them in the output.

## The data structures

All of these are in `decikit/pipeline/_engine/wiring/plan.py`.

`NodeVersion(id, name, producer, annotation)` is one written value. `producer` is the origin path of the node that
wrote it, or `None` for a pipeline input column. A branch's merged value is produced by the branch path and a loop's
carried value by the loop path. `annotation` is its declared type.

`Call(id, node, reads, writes)` is a `CallNode` with its versions: `reads[i]` feeds `node.inputs[i]` and
`writes[i]` receives `node.outputs[i]`. Its `codecs` field, computed in `__post_init__`, holds how each input, param
and output is stored, so a runner never inspects annotations per call.

`Sequence(node, children)` keeps the IR's shape. `Branch(node, condition, arms, merges)` holds one
`Merge(version, prior, arms)` per `modifies` name: on each row, `version` takes the taken arm's `arms[k]`, or
`prior` when that arm leaves the name alone (`arms[k] is None`). `prior` is `None` only when every arm writes the
name, so a name every arm writes need not exist before the branch. A name two or more arms emit (`.emit("name")` on
the arm's own flow, as every scorecard does) gets a `Merge` too, after the `modifies` ones: each row takes its own
arm's emitted version, and an arm that emits none gives `prior`, a version nothing writes, so null. That merged
version is the output column; it is not in `chains` and not in sight after the branch.

`Loop(node, condition, body, carries)` holds one `Carry(version, initial, last)` per carried name. `version` starts
as `initial`, is what the condition and the body read on every iteration, is set from `last` at the end of each
iteration, and is what nodes after the loop read.

`ScatterGather(node, column, body, fields, new_fields, out, accumulate)` pairs each item field the body uses with
a synthetic version produced by the node, lists the versions the body writes (gathered back into each item), and
`out`, the version of the list it hands on.

`Plan` collects it all:

| Field | Meaning |
|---|---|
| `root` | the resolved tree, the same shape as the IR |
| `calls` | every `Call` in execution order, a condition before its arms; `calls[i].id == i` |
| `versions` | every `NodeVersion`; `versions[i].id == i` |
| `inputs` | the input columns, as `Input`s declared by their first typed reader |
| `outputs` | output column name to version: input columns, values nothing reads, emitted values |
| `drops` | names to leave out of the output, frame columns included |
| `chains` | every produced version of each name, in production order |

Ids are positions: calls in walk order, versions in creation order. They depend on the IR's structure, never on
path text, so renaming a step leaves every id unchanged (`test_ids_do_not_depend_on_names`). A
[State](runners.md) is a dict from version id to array, and the [params](params.md) bundles are keyed by call id.

## How the walk works

`resolve` builds a `_Resolver` and walks the IR with a `_Scope`, a dict from name to the version in sight, plus
the first reader of each input column. A branch or loop gives its children child scopes
that start as copies of the parent's:

```mermaid
flowchart TD
    S["parent scope<br/>net_income→v0, expenses→v1,<br/>disposable_income→v2"]:::ir --> C["condition scope (child)<br/>+ salaried→v4"]:::ir
    C --> A0["arm 0 scope (child of condition)<br/>+ limit→v5"]:::ir
    C --> A1["arm 1 scope (child of condition)<br/>+ limit→v6"]:::ir
    A0 --> M["merge: limit→v7<br/>produced by credit/by_employment"]:::engine
    A1 --> M
    M --> P["parent scope after the branch<br/>+ limit→v7 only"]:::ir
    classDef ir fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
```

For each node the walk does this:

- A `CallNode` looks up each input in the scope, then writes each output as a new version produced by the call's
  path.
- A `SequenceNode` walks its children in the same scope, then records its `emits` and `drops`.
- A `BranchNode` runs the condition in a child scope, each arm in a child of that, then makes one merged version per
  `modifies` name and puts only those back in the parent scope, then one per name its arms emit in different
  versions. The condition's output is for routing and is not visible after the branch.
- A `LoopNode` looks up each carry's initial version, makes the carried version, walks the condition and body in a
  child scope where the carry names point at the carried versions, and takes each carry's `last` version from what
  the body left. The carried version is moved to the end of its chain, after the body's versions.
- A `ScatterGatherNode` reads its list column (as `list[dict]`), walks the body in an empty scope of its own, and
  writes its output. The body is wired as a pipeline of its own on one item: a name it has not written yet is a field
  of the item, a synthetic version, whether a step reads it, a branch keeps it or a loop starts from it. It never
  reads a column or a step's value of the pipeline around it. An emit inside the body adds no output column: what the
  body writes is gathered into each item anyway.

After the walk, `finish` builds the outputs, checks the drops and then the types.

## Reading a name nothing produced

`lookup` finds the name in the scope. When it is not there, `unbound` decides what the name is:

```mermaid
flowchart TD
    A["read of a name<br/>not in scope"]:::ir --> C{"its last version was written<br/>inside a finished branch or loop?"}:::ir
    C -- yes --> X1["WiringError: written only inside<br/>the branch; list it in modifies"]:::err
    C -- no --> B{"inside an each?"}:::ir
    B -- yes --> B1["a field of the item<br/>(a version produced by the each)"]:::engine
    B -- no --> D{"within the typo cutoff of a name<br/>produced earlier, and not declared?"}:::ir
    D -- no --> I["an input column<br/>(producer None)"]:::data
    D -- "yes, within two edits" --> X2["WiringError: did you mean ...?"]:::err
    D -- "yes, only similar" --> W["UserWarning, then<br/>an input column"]:::warn
    W --> I
    classDef ir fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef data fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
    classDef err fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.5px;
    classDef warn fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.5px;
```

### Typos

Candidates are names produced earlier in the walk, minus the reading node's own outputs (so `term_cap_a` may read
`term_cap`). `suggest` finds the closest at a difflib ratio of 0.8 (`TYPO_CUTOFF` in `decikit/_suggest.py`).
`_is_typo` then counts the edits: within two, unless the two names differ only in digits, it is an error.

```text
>>> resolve(flow(disposable_income, ratio, name="credit"))
WiringError: credit/ratio: input 'disposible_income' is not produced by any
  earlier step. Did you mean 'disposable_income' (produced by
  'credit/disposable_income')? Rename it, or
  relabel(reads={'disposible_income': 'disposable_income'}).
```

A name that is similar but more than two edits away is read as an input column with a warning:

```text
UserWarning: risk/total: reading 'entity_bureau_score' as an input column.
  It looks like 'entity_base_score' (produced by 'risk/entity_base_score');
  if it's a typo, rename it or
  relabel(reads={'entity_bureau_score': 'entity_base_score'}).
```

`applicant2_income` next to `applicant1_income` differs only in a digit, so it gets the warning, not the error. A
flow can declare such names as input columns on purpose with `flow(..., inputs=["entity_bureau_score"])`; a
declared name is never a typo candidate and never warns. Only earlier names are candidates, so in a `dag` written
in reverse dependency order, a typo of a later sibling silently becomes an input column (a known limit).

### Forward references

`write` checks whether the name it is about to write was read earlier as an input column by another node. If so,
the earlier reader saw the input column while everything after the writer sees the writer's value, which is almost
always a mistake:

```text
WiringError: risk/score reads 'bureau_score' as an input column, but
  risk/floor_score, which runs later, writes 'bureau_score'. Order is
  execution order: risk/score saw the input column, while anything after
  risk/floor_score sees risk/floor_score's value. Move risk/floor_score
  before risk/score, or rename one of the two.
```

A node that reads and writes the same name (the self-read waterfall, `cap_by_income(term_cap) -> term_cap`) is
allowed: the reader and the writer are the same path. Reading an input and narrowing it later in another step is
rejected, as decider2 did.

## One declared type per value

The last thing `resolve` does is `check_types` (`typed.py`): every value of the plan has one declared type, and every
read has its writer's type, or nothing is built. One `WiringError` lists every problem, each with the step, the value
and what to write:

```text
WiringError: 2 type problems in this pipeline:
  credit/ratio: argument 'debt' has no type; write its type, for example `debt: float`
  credit/label: output 'label' has no type; write its type, for example `-> float`
```

What counts as declared:

| Declared | Not declared |
|---|---|
| `float`, `int`, `bool`, `str`, `bytes`, a date or time, `Currency`, `Decimal[18, 2]`, each also with `\| None` | nothing, `Any`, `object` |
| `list[T]`, `list`, `dict`, a TypedDict, `Text`, `Struct[Item]`, `Columnar[Item]` | `int \| str` |
| a `Literal` of one type | `Literal["a", 1]` |
| a `type X = ...` alias or a `NewType` of any of these | |
| `param(5.0)` with no annotation: the default's type | `missing_as(0.0)` or `param(required=True)` with no annotation |
| a polars dtype in a frame step's `writes` | `pl.Decimal`, `pl.Null`, `pl.Object` |
| `branch("is_new", ...)`: the column is a `bool` | a lambda |

A frame step's `reads=["client_id"]` gives no type, so another step, or the frame step's own
`reads={"client_id": int}`, must.

`kind` maps an annotation to what the value is, and `fits` compares two kinds. A read fits its writer when both are
the same kind, or when an int is read as a float, also inside a list. `str`, `Text`, `bytes` and a `Literal` of text
are one kind, being ways to read one string, and so are a TypedDict, a `Struct` and a `dict`. A Decimal's kind has its
scale: `Currency` and `Decimal[18, 2]` are different types. Nothing is converted between a writer and a reader. The one
exception is a tree, table or scorecard, which may read a bool as the number 1 or 0: `flag == 1` is how a document
says it, and it only does arithmetic on the number.

```text
WiringError: risk/band reads 'score' as int, but risk/score writes it as
  float. Annotate both the same, and convert in the step that needs the other.
```

An input column, and a field of an `each`'s item, is written by no step, so its type is the one its first typed reader
declares, wherever that reader is (`T` and `T | None` agree). It becomes the version's `annotation`, and the column's
`Input` in `plan.inputs`. It is read once for all its readers, so they must agree exactly; an int column is not also a
float:

```text
WiringError: kyc/a reads input column 'age' as int, but kyc/b reads it as
  float; an input column has one type. Annotate both the same, and convert
  in the step that needs the other type.
```

The columns a frame step returns are free code's, so they are checked at run time, against its `writes`
([runners](runners.md#frame-steps)).

## Scopes: branches and loops

Names written inside an arm, a condition or a loop body stay there. Reading one after the branch, when nothing
outside wrote it, is an error rather than an input-column read, because otherwise the arm's write would be lost
silently:

```text
WiringError: credit/explain reads 'reason', but the only step writing it,
  credit/by_employment/lo, is inside branch credit/by_employment, which
  passes on only modifies=['limit'], so 'reason' is not visible after it.
  List 'reason' there to pass it on, or rename one of them if
  credit/explain means an input column.
```

`hidden` looks only at the last version of the name. An earlier version may have been passed on legitimately, into
a sibling arm's scope for instance. A scope still hides a name that also exists outside it: the reader after the
branch gets the outside version.

The branch and loop shapes have their own checks:

```text
WiringError: branch credit/by_employment: modifies 'limits', but no arm
  writes it
WiringError: branch credit/by_employment: the arms disagree on the type of
  'limit': credit/by_employment/hi writes float,
  credit/by_employment/lo_int writes int
WiringError: loop repay: carries 'balance', but the body never writes it
WiringError: loop repay: the starting value and the body disagree on the type
  of 'months': start writes int, repay/month/tick writes float
```

Arms must agree on a modified name's type because one merged column holds rows from different arms. A loop's starting
value and body must agree on a carry's type for the same reason: the body's value is copied into the carried column.
`check_types` compares them. The types must be the same, for their items too: of two TypedDicts the column would lose
the fields only one of them has, of a `Sequence[int]` and a `Sequence[float]` the fractions, and of two polars
`Datetime`s the time zone. Only another spelling of one type counts as that type:

| Spelling | Counts as |
|---|---|
| a type alias or `NewType` of `T`, `T \| None`, `Annotated[T, ...]` | `T` |
| a numpy number | the Python number |
| a `Literal` | the type of its choices |
| `Text`, but not inside another type | `str` |
| `Struct[R]`, `Columnar[R]` | `R`, `list[R]` |
| the dtypes `String`, `Binary`, `Boolean`, `Int64`, `Float64`, `Date`, `Time`, `Datetime("us")`, `Duration("us")`, and `List` of a type | the Python type |
| a Decimal | its class and scale |

`bytes` and `str` are two types here, though a step may read either as the other. An input column has the type its
first reader declares, and a tree or table declares the text it reads as `bytes`. So when one arm emits a column that
a tree reads, and another arm writes a `str` to that name, put a step before the tree that reads the column as `str`.
An input column that no step reads, which a branch only keeps, an arm only emits or a loop only starts from, takes the
type written beside it.

The loop carry works like this on the repayment loop from the [runners](runners.md) page:

```text
balance version 2 initial 0 None last 6 repay/month/pay
months  version 3 initial 1 None last 7 repay/month/tick
```

```mermaid
flowchart LR
    I["initial v0<br/>input column balance"]:::data --> V["carried v2<br/>producer repay"]:::engine
    V --> C["condition unpaid<br/>reads v2"]:::ir
    V --> B["body pay reads v2,<br/>writes v6"]:::ir
    B --> L["last v6"]:::engine
    L -- "copied into v2 at the end<br/>of each iteration" --> V
    V --> A["nodes after the loop<br/>read v2"]:::ir
    classDef ir fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef engine fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px;
    classDef data fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
```

Reads inside the loop do not count as consuming the carried version, so a carried value nothing reads after the
loop still reaches the output.

## Outputs, emits and drops

`finish` decides what reaches the output frame:

- every input column, including ones read only inside a branch or loop;
- every value in the root scope that nothing reads (`limit` and `affordable` above, but not `disposable_income`);
- every emitted value.

`emit("name")` adds the latest version of a name, unless a branch inside already emits a later one (its arms'
merged column), which it keeps: emitting a name twice outputs what emitting it once does. If a loop body emits a
name the loop carries, the column is the version the loop hands on: the value it ended with, or the starting value on
a row that never ran the body. `emit("name@path")` adds one version by its producer, the path
relative to the flow that declares the emit or absolute, as `step_map` and run reports use it; the column is named
as written. `emit("name@*")` adds every version, each as `name@<relative path>`. Emitting an input column nothing
reads makes it required.

```python
@step(outputs=("limit", "reason"))
def lo(disposable_income: float) -> tuple[float, str]:
    return disposable_income, "self-employed"

by_employment = branch(salaried, hi, lo, modifies=["limit"], name="by_employment")
p = flow(by_employment, name="credit")
resolve(p.emit("reason@by_employment/lo")).outputs.keys()
# dict_keys(['employment_type', 'disposable_income', 'limit',
#            'reason@by_employment/lo'])
```

The emit and drop errors suggest the closest name:

```text
WiringError: credit: emit('disposable_incme'): no step produces
  'disposable_incme'. Did you mean 'disposable_income'? (Input columns
  pass through to the output without an emit.)
WiringError: credit: drop('disposable_income'): 'disposable_income' is an
  internal value, not an input column, a final value or an emitted one,
  so there is nothing in the output to drop.
```

A drop of a name the plan has never seen is kept, because it may be a frame column no step reads, unless it is a
close match for a known name.

## interface

`node.interface()` returns the names a node reads from outside and the names it writes. A branch writes only its
`modifies` and a loop only its `carries` (and reads them too):

```text
>>> to_ir(credit).interface()
({'instalment', 'net_income', 'employment_type', 'expenses'},
 {'affordable', 'disposable_income', 'limit'})
```

`dag` uses it to sort members by dependency, `optimise` to check that its evaluator writes the score it names,
and `Step.relabel` to reject a name the step neither reads nor writes.

An `each` reads its list column and writes its output. So `relabel(reads={"items": "basket"})` on a flow holding
`each("items", ...)` is accepted, and building the IR then fails with `TypeError: can't relabel ScatterGatherNode`.

## Where wiring fails, and when

Every check runs at `resolve`, so at `Engine.bind`, `Step.compile`, `Step.run` and `Step.session`, before any data
is read. Every error is a `WiringError` (a `ValueError` and a `DecikitError`) naming the node path, except one:
an `Item` field that is itself a list or struct, in a `Columnar[Item]` or `Struct[Item]` input, is a `TypeError`
naming the Python spelling to use instead. A typo that is only
similar is a `UserWarning`. The [branches, loops and frames guide](../../guides/pipeline/branches-loops-frames.md) shows how
users meet these errors.

## Why wiring is shaped this way

The choices are these. Unknown names become input columns, decider2's rule, with the typo
check on top for names close to an earlier output. Forward references are errors, a finding of decider2's review;
the rule also rejects reading an input and narrowing it later, as decider2 did. Scopes hide arm-internal names because a branch's
contract is its `modifies` list; reading past it used to turn the arm's write into an input-column read without a
word. Versions are kept instead of overwritten so that `name@path` emits, the debugger's `state.versions("name@*")`
and traces can show every intermediate value.
