from __future__ import annotations

from typing import Collection, Iterable, Mapping

from decikit.pipeline._engine.ir.nodes import SequenceNode
from decikit.pipeline._engine.wiring.plan import NodeVersion
from decikit.exceptions import WiringError
from decikit._utils.suggest import TYPO_CUTOFF, suggest


class Drops:
    """What each `drop` removes: the value its name had when the flow dropping it ended, not a later write of the name."""

    def __init__(self, passthrough: set[int]) -> None:
        self.passthrough = passthrough
        self.asked: list[tuple[str, str]] = []
        self.dropped: set[tuple[str, int | None]] = set()

    def _key(self, name: str, v: NodeVersion | None) -> tuple[str, int | None]:
        # The frame's own column has one key, whether or not a step has read it yet.
        return name, None if v is None or v.id in self.passthrough else v.id

    def flow_ended(self, node: SequenceNode, names: Mapping[str, NodeVersion], emitted: Mapping[str, NodeVersion]) -> None:
        # Emits first: a flow's own drop beats its emit, and its emit brings back what a flow inside it dropped.
        self.dropped -= {self._key(spec, emitted.get(spec)) for spec in node.emits}
        for name in node.drops:
            self.asked.append((node.origin.path, name))
            self.dropped |= {self._key(name, v) for v in [m[name] for m in (names, emitted) if name in m] or [None]}

    def pass_on(self, name: str, v: NodeVersion, inner: Iterable[NodeVersion | None]) -> None:
        """`v`, which a branch or loop hands on, is dropped if a value it takes from `inner` is."""
        self.dropped.discard((name, v.id))
        if any(self._key(name, x) in self.dropped for x in inner if x is not None):
            self.dropped.add((name, v.id))

    def item_ended(self, path: str, names: Collection[str]) -> None:
        # Every name of an item is gathered as its field, so a drop of one does nothing.
        for where, name in self.asked:
            if name in names and f"{where}/".startswith(f"{path}/"):
                raise _nothing_to_drop(where, name)

    def apply(self, outputs: dict[str, NodeVersion], produced: Collection[str], read: set[int],
              barrier: bool) -> tuple[str, ...]:
        """Remove the dropped columns from `outputs`, and return the names to leave out, frame columns included."""
        for where, name in self.asked:
            if name in outputs:
                continue
            if name in produced:
                # A dropped value nothing read was a final one, though a later step wrote the name again and used that up.
                own = {i for n, i in self.dropped if n == name}
                if barrier or not own or None in own or own & read:
                    raise _nothing_to_drop(where, name)
                continue
            near = None if barrier else suggest(name, [*outputs, *produced], TYPO_CUTOFF)
            if near is not None:
                raise WiringError(f"{where or '<root>'}: drop({name!r}): no such value. Did you mean {near!r}?")
        gone = tuple(name for name in dict.fromkeys(name for _, name in self.asked)
                     if self._key(name, outputs.get(name)) in self.dropped)
        for name in gone:
            outputs.pop(name, None)
        return gone


def _nothing_to_drop(where: str, name: str) -> WiringError:
    return WiringError(
        f"{where or '<root>'}: drop({name!r}): {name!r} is an internal value, not an input "
        "column, a final value or an emitted one, so there is nothing in the output to drop."
    )
