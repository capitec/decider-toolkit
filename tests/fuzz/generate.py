"""Random pipelines and rows. Everything comes from one `random.Random(seed)`, so a seed always gives the same case."""
import inspect
import random
from collections.abc import Callable
from functools import cache
from typing import Any, NamedTuple, get_type_hints

from decikit.types import Currency, Text
from tests.fuzz.nodes import Branch, Call, Each, Flow, Loop, everything, hands_on
from tests.fuzz.pool import CONDITIONS, FRAME_STEPS, ITEM, ROW, STEPS, TIERS, VALUES
from tests.fuzz.reference import Refused, Wiring, optional


class Case(NamedTuple):
    tree: Flow
    data: list[dict]            # only the columns the caller sends
    inferred: bool = False      # the frame has no schema, so a column of nulls is Null; a record has plain Decimals


def case(seed: int) -> Case:
    rng = random.Random(seed)
    tree = pipeline(rng)
    columns = Wiring(tree).inputs
    if rng.random() < 0.3:
        # A column the pipeline does not know. Not an amount: `unread_amount_beside_a_frame_step` is still open.
        unknown = [n for n, t in ROW.items() if t is not Currency and f"'{n}'" not in str(tree)]
        columns = columns | {*rng.sample(unknown, min(1, len(unknown)))}
    nodes = everything(tree)
    # A list column of 1,024 items or more in the batch takes another path through the engine.
    sizes = {(5, 3): 85, (1, 3): 5, (20, 3): 5, (0, 0): 2, (60, 40): 20 if "items" in columns else 1}
    count, items = rng.choices([*sizes], [*sizes.values()])[0]
    data = rows(rng, columns, count, items)
    if rng.random() < 0.25 and not any(isinstance(n, Call) and n.frame for n in nodes):
        # A frame step and an emit need their columns.
        needed = {n for node in nodes if isinstance(node, Flow) for n in node.emits}
        absent = {n for n in sorted(columns - needed) if rng.random() < 0.4}
        data = [{n: v for n, v in row.items() if n not in absent} for row in data]
    return Case(tree, data, rng.random() < 0.3)


def pipeline(rng: random.Random) -> Flow:
    """A pipeline decikit must accept: one the reference refuses is thrown away."""
    while refused(tree := draft(rng)):
        pass
    return tree


def draft(rng: random.Random) -> Flow:
    return Maker(rng).flow(ROW, 2, rng.randint(1, 5))


def refused(tree: Flow) -> bool:
    try:
        Wiring(tree)
    except Refused:
        return True
    return False


def rows(rng: random.Random, columns: set[str], count: int, items: int) -> list[dict]:
    """`count` rows of awkward values. One case in three has no nulls, and one in three has columns of only nulls."""
    nulls, blank = rng.choice([0.0, 0.1, 0.4]), rng.choice([0.0, 0.0, 0.3])
    names = [("row", n) for n in sorted(columns)] + [("item", n) for n in ITEM]
    empty = {name for name in names if rng.random() < blank}

    def some(kind: str, name: str, t: type) -> Any:
        return None if (kind, name) in empty or rng.random() < nulls else rng.choice(VALUES[t])

    def cell(name: str) -> Any:
        if ROW[name] is not list:
            return some("row", name, ROW[name])
        return [{f: some("item", f, t) for f, t in ITEM.items()} for _ in range(rng.randint(0, items))]

    return [{n: cell(n) for n in sorted(columns)} for _ in range(count)]


# ---- pipelines -------------------------------------------------------------------------------------------------------

@cache
def signature(fn: Any) -> tuple[dict[str, type], type]:
    """The type of each input, params left out, and of the result."""
    if fn in FRAME_STEPS:
        return {n: plain(t) for n, t in fn.inputs}, plain(dict(fn.outputs)["out"])
    hints = {n: plain(t) for n, t in get_type_hints(fn).items()}
    result = hints.pop("return")
    return {n: t for n, t in hints.items() if n not in params(fn)}, result


def params(fn: Callable) -> set[str]:
    return {n for n, p in inspect.signature(fn).parameters.items() if hasattr(p.default, "field_info")}


def plain(t: Any) -> type:
    t = t.__args__[0] if optional(t) else t
    return {Text: str, list[dict]: list}.get(t, t)


class Maker:
    """Makes nodes that read and write the names in `types`: `ROW`, or `ITEM` inside an `each`."""

    def __init__(self, rng: random.Random) -> None:
        self.rng, self.count = rng, 0

    def name(self, kind: str) -> str:
        self.count += 1
        return f"{kind}{self.count}"

    def some(self, names: Any, chance: float) -> tuple[str, ...]:
        return tuple(n for n in names if self.rng.random() < chance)

    def call(self, fns: Any, types: dict[str, type], out: str | None = None) -> Call:
        """One of `fns` that these names can feed, writing `out` or any name of its result's type."""
        # Two steps of one item cannot both have a param of one name.
        fits = [(fn, *signature(fn)) for fn in fns if types is ROW or not params(fn)]
        fits = [f for f in fits if {*f[1].values(), *(() if out else (f[2],))} <= {*types.values()}]
        want = self.rng.choice(sorted({f[2] for f in fits}, key=str))   # the type first, or money hardly ever turns up
        fn, args, result = self.rng.choice([f for f in fits if f[2] is want])
        named = lambda t: self.rng.choice([n for n, u in types.items() if u is t])
        return Call(self.name("s"), fn, {a: named(t) for a, t in args.items()}, out or named(result))

    def test(self, types: dict[str, type]) -> Call:
        # Not "test1": emit("items") is refused as a likely typo of it.
        return self.call(TIERS if self.rng.random() < 0.25 else CONDITIONS, types, out=self.name("if"))

    def node(self, types: dict[str, type], depth: int) -> Any:
        rng, kind = self.rng, self.rng.random()
        if depth == 0 or kind < 0.55:
            return self.call(STEPS, types)
        if kind < 0.75:
            return self.branch(types, depth)
        if kind < 0.87:
            body = self.flow(types, depth - 1, rng.randint(1, 3))
            return Loop(self.name("loop"), self.test(types), body, self.handed_on(body), rng.randint(1, 3))
        if types is ITEM:
            return self.flow(types, depth - 1, 2)
        if kind < 0.94:
            body = self.flow(ITEM, 1, rng.randint(1, 3))
            return Each(self.name("each"), "items", body, rng.choice(["items", "scored"]))
        return self.call(FRAME_STEPS, types)

    def branch(self, types: dict[str, type], depth: int) -> Branch:
        rng = self.rng
        if rng.random() < 0.2:
            condition, fn = rng.choice([n for n, t in types.items() if t is bool]), None
        else:
            condition = self.test(types)
            fn = condition.fn
        arms = tuple(self.flow(types, depth - 1, rng.randint(1, 2))
                     for _ in range(3 if fn in TIERS else rng.choice([1, 2, 2])))
        if rng.random() < 0.2:      # every arm emits one name, as the scorecards of two segments do
            name = rng.choice(sorted(set().union(*map(hands_on, arms))))
            arms = tuple(a if name in (*a.emits, *a.drops) else a._replace(emits=(*a.emits, name)) for a in arms)
        nullable = fn is None or optional(get_type_hints(fn)["return"])
        nulls = rng.choice(["otherwise", arms[0].name, "error"]) if nullable else "error"
        return Branch(self.name("branch"), condition, arms, self.handed_on(*arms), nulls)

    def handed_on(self, *flows: Flow) -> tuple[str, ...]:
        """Most of the names these write, and at least one."""
        wrote = sorted(set().union(*map(hands_on, flows)))
        return self.some(wrote, 0.8) or (wrote[0],)

    def flow(self, types: dict[str, type], depth: int, size: int) -> Flow:
        rng, name = self.rng, self.name("flow")
        flow = Flow(name, tuple(self.node(types, depth) for _ in range(size)))
        wrote, read = hands_on(flow), outside(flow)
        flow = flow._replace(emits=tuple(n for n in types if rng.random() < (0.15 if n in wrote else 0.02)))
        if types is ITEM:
            return flow                 # an item keeps all its fields, and its names cannot be relabelled
        flow = flow._replace(drops=tuple(n for n in self.some(sorted(wrote | read), 0.08) if n not in flow.emits))
        if any(isinstance(n, Each) for n in everything(flow)):
            return flow                 # an each cannot be relabelled
        writes = self.renamed(wrote - {*flow.drops}, types, wrote)
        inside = {n.out for n in everything(flow) if isinstance(n, Call)}    # a name read first and written later
        reads = self.renamed(read - {*writes.values()} - inside, types, set())
        return flow._replace(reads=reads, writes=writes)

    def renamed(self, names: set[str], types: dict[str, type], taken: set[str]) -> dict[str, str]:
        """Sometimes one of `names`, under another name of its type."""
        if not names or self.rng.random() > 0.1:
            return {}
        old = self.rng.choice(sorted(names))
        new = [n for n, t in types.items() if t is types[old] and n != old and n not in taken]
        return {old: self.rng.choice(new)} if new else {}


def outside(flow: Flow) -> set[str]:
    try:
        return Wiring(flow).inputs
    except Refused:
        return set()
