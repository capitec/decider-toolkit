"""Keep `@decikit_function` functions as functions in the API reference.

Each dispatcher has a sibling `.pyi` declaring `class _Gini(BaseStub): ...` and
`gini: _Gini`. Griffe prefers a stub member over a source member of another
kind, so `gini` would render as an attribute with no docstring. Dropping both
stub members before the merge leaves the source `def gini(...)` and its
docstring in place.
"""

from typing import Any

import griffe


class StubDispatchers(griffe.Extension):
    def on_module_members(self, *, mod: griffe.Module, **kwargs: Any) -> None:
        if mod.filepath is None or getattr(mod.filepath, "suffix", None) != ".pyi":
            return
        stubs = {
            name
            for name, member in mod.members.items()
            if not member.is_alias
            and member.is_class
            and any(str(base).rsplit(".", 1)[-1] == "BaseStub" for base in member.bases)
        }
        for name, member in list(mod.members.items()):
            if member.is_alias or not member.is_attribute:
                continue
            if str(member.annotation) in stubs:
                mod.del_member(name)
        for name in stubs:
            mod.del_member(name)
