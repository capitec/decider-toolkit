"""How a step's Python body runs, row by row: the one loop the interpreter and a compiled run's `Fallback` share."""
from __future__ import annotations

from itertools import repeat
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from decikit.exceptions import DecikitError
from decikit.pipeline._engine.boundary.convert import PLAIN, beyond, one, refuse, rule_for
from decikit.pipeline._engine.codec import plain, throughout
from decikit.pipeline._engine.compile.declared import check_output, may_hold, schema_of
from decikit.pipeline._engine.types import is_raw
from decikit.pipeline._engine.wiring.plan import Call
from decikit.types.text import Text


class PythonBody:
    """A call's `fn` with everything about it that doesn't change between runs; `dtypes` is what each output is stored as.

    Examples
    --------
    ```python
    body = PythonBody(call, call.node.fn, [np.dtype(np.float64)])
    [(values, valid)] = body.run([[1.0, 2.0]], (), 2)   # `valid` is None when no row returned None
    ```
    """

    __slots__ = ("call", "fn", "dtypes", "args", "consts", "decode", "decode_params", "stores", "single", "checked")

    def __init__(self, call: Call, fn: Callable, dtypes: Sequence[np.dtype]):
        node = call.node
        scalar = node.kind == "scalar"
        inputs, params, outputs = call.codecs
        self.call, self.fn, self.dtypes = call, fn, dtypes
        self.args = [i.arg for i in node.inputs] if scalar else None
        self.consts = dict(node.consts) if scalar else tuple(v for _, v in node.consts)
        # Only a function takes a Decimal as one; a row node reads its int64.
        self.decode = [c.decode if scalar else None for c in inputs]
        self.decode_params = [(d.arg, c.decode) for d, c in zip(node.params, params)]
        # Per output: how it is encoded, whether to look for a `Text` all through it, the types stored without a look at
        # the value (`None` for any), its rule, and what a null is stored as.
        self.stores = []
        # Only a step that reads a `Text` can return one, and the check of a declared shape finds it where the type names
        # every part. To look through each returned dict for one takes longer than the rest of the step.
        reads_text = scalar and any(is_raw(i.annotation) for i in node.inputs)
        for k, (codec, o, dtype) in enumerate(zip(outputs, node.outputs, dtypes)):
            rule = rule_for(o.annotation)
            if rule.dtype.kind != dtype.kind:
                rule = rule_for(int)   # a compiled row node returns a text output as its code
            exact = PLAIN.get(dtype.kind) or (rule.exact if scalar else None)
            deep = reads_text and dtype == object and (schema_of(o.annotation) is None or may_hold(o.annotation, kind=Text))
            self.stores.append((k, codec.encode, deep, exact, rule, None if dtype == object else 0))
        self.single = scalar and len(outputs) == 1
        # A number, a Decimal or text has its declared type already; only a dict or a list can be a wrong shape.
        self.checked = [(k, o) for k, o in enumerate(node.outputs) if scalar and schema_of(o.annotation) is not None]

    def run(self, cols: Iterable[list], bundle: tuple, n: int, rows: np.ndarray | None = None,
            *visit: Callable[[str], None]) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """Each output's `(array, valid)`. `rows` maps a position in `cols` to the run's row, for errors."""
        fn, args, single, path = self.fn, self.args, self.single, self.call.node.origin.path
        cols = [list(map(d, c)) if d else c for d, c in zip(self.decode, cols)]
        if args is not None:
            fixed = self.consts if not bundle else self.consts | {a: d(b) if d else b
                                                                  for (a, d), b in zip(self.decode_params, bundle)}
        outs = [np.empty(n, dtype) for dtype in self.dtypes]
        masks: list = [None] * len(outs)   # made when a null turns up
        for r, row in enumerate(zip(*cols) if cols else repeat((), n)):
            try:
                result = fn(row, bundle, self.consts, *visit) if args is None else fn(**dict(zip(args, row)), **fixed)
                if not single and len(result) != len(outs):
                    raise ValueError(f"{path}: returned {len(result)} values per row, but declares {len(outs)} outputs")
            except Exception as e:
                e.add_note(f"in step {path}, row {r if rows is None else int(rows[r])}")
                raise
            for (k, encode, deep, exact, rule, null), x in zip(self.stores, (result,) if single else result):
                try:
                    x = encode(throughout(plain, x) if deep else x)
                    if x is None:
                        if masks[k] is None:
                            masks[k] = np.ones(n, np.bool_)
                        masks[k][r], x = False, null
                    elif exact is not None and type(x) not in exact:
                        x = one(x, rule, lambda _: self._output(k, r, n, rows))
                    outs[k][r] = x
                except DecikitError:
                    raise
                except OverflowError:
                    raise beyond(self._output(k, r, n, rows), rule, x) from None
                except TypeError:
                    raise refuse(self._output(k, r, n, rows), rule, x) from None
        for k, decl in self.checked:
            if (changed := check_output(path, decl, outs[k].tolist(), rows)) is not None:
                outs[k] = np.fromiter(changed, object, n)
        return list(zip(outs, masks))

    def _output(self, k: int, r: int, n: int, rows: np.ndarray | None) -> str:
        at = f" (row {r if rows is None else int(rows[r])})" if n > 1 else ""
        return f"step '{self.call.node.origin.path}' output '{self.call.writes[k].name}'{at}"
