from __future__ import annotations

import difflib
import re
from typing import Iterable

# A hint only decorates an error already being raised, so a loose match costs nothing. A caller
# that raises because of a match uses this stricter cutoff: a loose one would be a false error.
TYPO_CUTOFF = 0.8


def suggest(name: str, candidates: Iterable[str], cutoff: float = 0.6) -> str | None:
    # The candidate closest to `name`, never `name` itself.
    matches = difflib.get_close_matches(name, [c for c in candidates if c != name], n=1, cutoff=cutoff)
    return matches[0] if matches else None


def hint(name: str, candidates: Iterable[str], prefix: str = "") -> str:
    near = suggest(name, candidates)
    return f" Did you mean '{prefix}{near}'?" if near else ""


def is_typo(name: str, near: str) -> bool:
    # Within two edits, unless only digits differ (`applicant2_income` next to `applicant1_income`).
    ops = difflib.SequenceMatcher(None, name, near).get_opcodes()
    edits = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")
    return edits <= 2 and re.sub(r"\d", "", name) != re.sub(r"\d", "", near)


def same_words(name: str, near: str) -> bool:
    # A column with a word more or fewer, or a different unrelated word (`gross`/`net`), is another column, not a misspelling.
    a, b = name.split("_"), near.split("_")
    return len(a) == len(b) and all(difflib.SequenceMatcher(None, x, y).ratio() >= 0.35 for x, y in zip(a, b) if x != y)
