from __future__ import annotations

import decimal
import hashlib
import json
import pickle
from dataclasses import dataclass
from typing import Any, Iterable, Mapping
from warnings import warn

from pydantic import ValidationError

from decikit.pipeline._engine.ir.decls import ParamDecl
from decikit.pipeline._engine.params.models import NodeParams
from decikit.pipeline._engine.params.tables import rows_like
from decikit.exceptions import ParamsError, ShadowedTableWarning
from decikit.types import Decimal
from decikit.types.exact import refuse_converted
from decikit._utils.suggest import hint, suggest


@dataclass(frozen=True, slots=True)
class Validation:
    """The result of validating one node's params.

    `bundle` is the namedtuple passed to the node's function, or `None` when
    there are `errors`. `warnings` lists values replaced by their default under
    `on_invalid="warn"`.
    """

    bundle: tuple | None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def check(self, rows: int | None = None) -> Validation:
        """Raise `ParamsError` if invalid; otherwise return self.

        Examples
        --------
        ```python
        bundle = validate_node(node, doc).check(rows=len(df)).bundle
        ```
        """
        if self.errors:
            suffix = f" (affects {rows} row{'' if rows == 1 else 's'})" if rows is not None else ""
            raise ParamsError("invalid params" + suffix + ":\n" + "\n".join(self.errors))
        return self


def _local_view(doc: Mapping, path: str) -> Any:
    view: Any = doc
    for part in path.split("/"):
        view = view.get(part, {}) if isinstance(view, Mapping) else view
    return view


def _where(decl: ParamDecl) -> str:
    return f"shared param '{decl.shared_key}'" if decl.shared_key else f"param '{decl.name}'"


def _message(node: NodeParams, by_name: dict, err: dict) -> str:
    loc = err["loc"]
    decl = by_name[loc[0]]
    where = _where(decl)
    like = "" if decl.schema is None else rows_like(dict(decl.schema))
    if err["type"] == "missing" and len(loc) == 1:
        return f"{node.path}: {where} is required but missing" + (f"; {like}" if like else "")
    # A table's own row errors are located as (param, row, column).
    at = f"row {loc[1]}, column {loc[2]!r}: " if len(loc) == 3 and isinstance(loc[1], int) else ""
    got = "" if at and err["type"] == "missing" else f" (got {err['input']!r})"
    text = f"{node.path}: {where}: {at}{err['msg']}{got}"
    return text + (f"; {like}" if like and like not in text else "")


def warn_shadowed_tables(nodes: Iterable[NodeParams], doc: Mapping | None) -> None:
    """Warn once per seeded table that params document `doc` sets, naming the table, its config document and the key."""
    if not isinstance(doc, Mapping):
        return  # validation reports a document that is not a mapping
    shared = doc.get("shared")
    shared = shared if isinstance(shared, Mapping) else {}
    for node in nodes:
        local = _local_view(doc, node.path)
        for d in node.decls:
            if d.seeded_from is None or d.allow_override:
                continue
            key = "".join(f'["{part}"]' for part in (["shared", d.shared_key] if d.shared_key else [*node.path.split("/"), d.name]))
            if (d.shared_key in shared) if d.shared_key else (isinstance(local, Mapping) and d.name in local):
                warn(
                    f"params key {key} sets table `{d.name}` of {node.path}, whose default rows come from config document "
                    f"`{d.seeded_from}`; the params rows replace the document's. Remove the key to use the document, or "
                    "silence this: warnings.filterwarnings(\"ignore\", category=ShadowedTableWarning), "
                    "DECIKIT_BUILD__WARN_SHADOWED_TABLES=false, or param_table(..., allow_override=True).",
                    ShadowedTableWarning)


def validate_node(node: NodeParams, doc: Mapping, stored: bool = False) -> Validation:
    """Validate one node's view of a params document.

    The view is the node's own entry (`doc["term"]["cap_by_income"]` for node
    `term/cap_by_income`) plus the `doc["shared"]` keys it uses. Anything
    missing falls back to the node's own default. An invalid value is an error,
    or is replaced by its default when its param says `on_invalid="warn"` or
    `"default"`.

    `stored` is for a document that is kept, not one passed to a run: there `"36"` or `true` for a number is an
    error as well. A run reads them as 36.0 and 1.0, because comparing every value would slow a new document down.

    Examples
    --------
    ```python
    result = validate_node(node, {"term": {"cap_by_income": {"cap": 36.0}}})
    result.errors, result.bundle.cap  # (), 36.0
    ```
    """
    local = _local_view(doc, node.path)
    if not isinstance(local, Mapping):
        return Validation(None, (f"{node.path}: expected a mapping of params, got {local!r}",))
    shared = doc.get("shared", {})
    errors = []
    by_arg = {d.arg: d.name for d in node.decls if d.shared_key is None and d.arg != d.name}
    for key in local:
        if key not in node.local_names:
            close = suggest(key, node.local_names)
            msg = (f"; did you mean '{by_arg[key]}' (it feeds argument '{key}')?" if key in by_arg
                   else f"; did you mean '{close}'?" if close
                   else f"; its params are {sorted(node.local_names)}")
            errors.append(f"{node.path}: unknown param '{key}'{msg}")
    values = {d.name: local[d.name] for d in node.decls if d.shared_key is None and d.name in local}
    values |= {d.name: shared[d.shared_key] for d in node.decls if d.shared_key is not None and d.shared_key in shared}

    by_name = {d.name: d for d in node.decls}
    warnings = []
    context = "stored" if stored else None
    try:
        model = node.model.model_validate(values, context=context)
    except ValidationError as e:
        model = None
        for err in e.errors():
            decl, msg = by_name[err["loc"][0]], _message(node, by_name, err)
            if decl.required or decl.on_invalid == "error":
                errors.append(msg)
            else:
                values.pop(decl.name, None)
                if decl.on_invalid == "warn":
                    warnings.append(msg + "; using the default")
    if errors:
        return Validation(None, tuple(errors), tuple(warnings))
    if model is None:
        model = node.model.model_validate(values, context=context)
    for name, given in values.items() if stored else ():
        try:
            refuse_converted(given, getattr(model, name))
        except ValueError as e:
            errors.append(f"{node.path}: {_where(by_name[name])}: {e}")
    if errors:
        return Validation(None, tuple(errors), tuple(warnings))
    return Validation(node.bundle(getattr(model, d.name) for d in node.decls), (), tuple(warnings))


def _encode(value: Any) -> str:
    # A value JSON can't write (a Decimal, a date, a numpy number) is keyed by its type and content. A Decimal's
    # repr is all of its value; anything else is pickled, since a repr can shorten a large value, and two
    # values sharing a key would share a validation.
    try:
        content = (repr(value) if isinstance(value, (decimal.Decimal, Decimal))
                   else hashlib.sha256(pickle.dumps(value)).hexdigest())
    except Exception:
        content = repr(value)
    return f"{type(value).__module__}.{type(value).__qualname__}:{content}"


def document_key(doc: Mapping) -> str:
    """A content hash identifying a params document; equal documents share a key.

    Examples
    --------
    ```python
    key = document_key({"shared": {"base_rate": 5.0}})
    ```
    """
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=_encode).encode()).hexdigest()


def merge(base: Mapping | None, extra: Mapping | None) -> dict:
    """`extra` merged over `base`, nested dicts merged key by key; neither is changed.

    Examples
    --------
    ```python
    merge({"term": {"cap": 36.0, "floor": 6.0}}, {"term": {"cap": 48.0}})   # cap 48.0, floor 6.0
    ```
    """
    out = dict(base or {})
    for k, v in (extra or {}).items():
        out[k] = merge(out.get(k), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class ParamsCache:
    """Validation results per (params document, node path); a document seen before is never revalidated.

    Examples
    --------
    ```python
    cache = ParamsCache()
    key = document_key(doc)
    cache.get(key, node.path)               # None
    bundle = cache.validate(key, doc, node).check().bundle
    cache.get(key, node.path).bundle        # the same bundle
    ```
    """

    # ponytail: unbounded; add eviction when a long-lived server sees many distinct documents.
    def __init__(self) -> None:
        self._results: dict[tuple[str, str], Validation] = {}
        self._last: tuple[Any, str] = (None, "")

    def key(self, doc: Mapping) -> str:
        """`document_key(doc)`, hashed once while the same document object is passed call after call.

        The document is treated as immutable: one edited in place and passed
        again keeps its old key, so pass an edited copy instead.

        Examples
        --------
        ```python
        cache.key(doc) == document_key(doc)   # True; the second call with `doc` costs nothing
        ```
        """
        # One slot holding the document itself, so its id can't be reused by another object while cached.
        # ponytail: one document per cache; a small dict if callers alternate documents on one executable.
        last = self._last
        if last[0] is doc:
            return last[1]
        key = document_key(doc)
        self._last = (doc, key)
        return key

    def get(self, key: str, path: str) -> Validation | None:
        return self._results.get((key, path))

    def validate(self, key: str, doc: Mapping, node: NodeParams) -> Validation:
        result = self._results.get((key, node.path))
        if result is None:
            # setdefault: threads validating the same node at once all end up using the first result.
            result = self._results.setdefault((key, node.path), validate_node(node, doc))
        return result


def check_namespaces(doc: Mapping[str, Any], nodes: Mapping[Any, NodeParams]) -> None:
    """Raise `ParamsError` for any entry of `doc` that names no step with params, or no shared key.

    The error lists every step with params and its param names. An empty
    entry (`{}`) is accepted anywhere: it sets nothing.

    Examples
    --------
    ```python
    check_namespaces({"kap": {"cap": 12.0}}, nodes)   # ParamsError: ... Did you mean 'cap'?
    ```
    """
    if not isinstance(doc, Mapping):
        raise ParamsError(f"a params document is a mapping of step paths, got {type(doc).__name__}")
    paths = {n.path for n in nodes.values()}
    shared = {d.shared_key for n in nodes.values() for d in n.decls if d.shared_key is not None}
    given = doc.get("shared", {})
    if not isinstance(given, Mapping):
        raise ParamsError(f"params document: 'shared' is a mapping of shared param names to values, got {given!r}")
    for key in given:
        if key not in shared:
            raise ParamsError(f"params document: no step uses shared param '{key}'.{hint(key, shared)}"
                              f" Shared params: {sorted(shared)}.")
    _walk({k: v for k, v in doc.items() if k != "shared"}, "", paths, nodes)


def _walk(level: Mapping[str, Any], prefix: str, paths: set[str], nodes: Mapping[Any, NodeParams]) -> None:
    for key, sub in level.items():
        path = prefix + key
        # An empty entry sets nothing; templates write one for steps without params.
        if path in paths or (isinstance(sub, Mapping) and not sub):
            continue
        if isinstance(sub, Mapping) and any(p.startswith(path + "/") for p in paths):
            _walk(sub, path + "/", paths, nodes)
            continue
        siblings = {p[len(prefix):].split("/")[0] for p in paths if p.startswith(prefix)}
        raise ParamsError(f"params document: no step with params at '{path}'.{hint(key, siblings, prefix)}"
                          + _expected(nodes))


def _expected(nodes: Mapping[Any, NodeParams]) -> str:
    if not nodes:
        return " This pipeline has no params; pass no params document, or {}."
    steps = sorted(f"{n.path} ({', '.join(d.name for d in n.decls)})" for n in nodes.values())
    return (" The document nests params by step path; steps with params: " + "; ".join(steps)
            + ". pipeline.parameters().defaults() builds a complete document.")
