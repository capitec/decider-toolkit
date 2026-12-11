import ast
import functools
import hashlib
import re
from pathlib import Path

from tests.conventions_allowlists import (
    BIG_ALL,
    KERNEL_DECORATOR,
    LAYER_CYCLE,
    LONG_FILE,
    NAMESPACE_PRIVATE_IMPORT,
    NO_ALL,
    PRIVATE_IMPORT,
    SHARED_STATE,
    STEP_MODULE,
    UPWARD_IMPORT,
)

DECIKIT = Path(__file__).resolve().parent.parent / "decikit"
ENGINE = DECIKIT / "pipeline" / "_engine"
MAX_LINES = 500
BANNED = re.compile(r"doc \d\d|§|EXPERIMENTS")


def _files():
    return sorted(DECIKIT.rglob("*.py"))


def _rel(p):
    return p.relative_to(DECIKIT).as_posix()


def test_no_file_over_500_lines_unless_allowlisted():
    long = {f"{_rel(p)} ({n} lines)": _rel(p) for p in _files() if (n := len(p.read_text().splitlines())) > MAX_LINES}
    _fail("split these into packages or allowlist them with a reason", [k for k, v in long.items() if v not in LONG_FILE])
    _stale(LONG_FILE, long.values(), "LONG_FILE")


def test_no_references_to_docs_or_experiments():
    hits = [
        f"{_rel(p)}:{i}: {line.strip()}"
        for p in _files()
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if BANNED.search(line)
    ]
    _fail("code must not reference docs, sections or experiments", hits)


# --- public surface ---------------------------------------------------------

ALL_BUDGET = 25
LAYERS = {
    0: "exceptions __init__ _utils types visualisations",
    1: "pipeline",
    2: "analytics _settings",
    3: "lab",
    4: "_tooling serving __main__",
}
LAYER = {name: n for n, names in LAYERS.items() for name in names.split()}
KERNEL_DECORATORS = {"overload", "overload_method", "overload_attribute", "overload_classmethod", "intrinsic",
                     "register_jitable", "typeof_impl", "register_model", "box", "unbox", "lower_builtin",
                     "lower_cast", "lower_getattr", "lower_setattr", "lower_constant", "type_callable", "infer_global"}
MUTATORS = {"update", "pop", "append", "add", "setdefault", "clear", "extend", "remove", "discard", "popitem",
            "insert", "sort", "reverse"}
LOCKED_METHODS = {"__init__", "_compile", "_build"}


def _is_private(segment):
    return segment.startswith("_") and not (segment.startswith("__") and segment.endswith("__"))


def _parts(p):
    return p.relative_to(DECIKIT).with_suffix("").parts


def _dotted(p):
    return ".".join(_parts(p)).removesuffix(".__init__")


def _unit(p):
    return _parts(p)[0]


@functools.cache
def _tree(p):
    return ast.parse(p.read_text())


def _exists(module):
    base = DECIKIT.parent.joinpath(*module.split("."))
    return base.with_suffix(".py").exists() or (base / "__init__.py").exists()


def _imports(p):
    """Yield (lineno, imported module, private name or None) for every decikit import in a file, nested ones included."""
    package = ["decikit", *_parts(p)[:-1]]
    for node in ast.walk(_tree(p)):
        if isinstance(node, ast.Import):
            mods = [(a.name, None) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(package[: len(package) - node.level + 1]) if node.level else ""
            module = ".".join(x for x in (base, node.module) if x)
            mods = []
            for a in node.names:
                if _exists(f"{module}.{a.name}"):
                    mods.append((f"{module}.{a.name}", None))
                else:
                    mods.append((module, a.name if _is_private(a.name) else None))
        else:
            continue
        for module, name in mods:
            if module == "decikit" or module.startswith("decikit."):
                yield node.lineno, module, name


def _edges():
    """Every (importer file, line, imported module, private name or None, imported top-level unit)."""
    for p in _modules():
        for line, module, name in _imports(p):
            parts = module.split(".")
            yield p, line, module, name, parts[1] if len(parts) > 1 else "__init__"


def _fail(message, items):
    assert not items, message + ":\n" + "\n".join(sorted(items))


def _stale(allowlist, used, name):
    gone = sorted(set(allowlist) - set(used))
    assert not gone, f"{name} has entries that no longer apply, delete them:\n" + "\n".join(gone)


def _all_names(p):
    for node in _tree(p).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            return node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else []
    return None


def _modules():
    return [p for p in _files() if "templates" not in p.parts]


def _public(p):
    return p.name != "__main__.py" and not any(_is_private(s) for s in _parts(p))


def test_public_modules_define_all():
    missing = {_rel(p) for p in _modules() if _public(p) and _all_names(p) is None}
    _fail("add __all__ to these public modules, or make the module private with a leading underscore",
          missing - NO_ALL.keys())
    _stale(NO_ALL, missing, "NO_ALL")


def test_public_packages_stay_within_all_budget():
    big = {
        p.parent.relative_to(DECIKIT).as_posix() or "."
        for p in _modules()
        if p.name == "__init__.py" and _public(p) and len(_all_names(p) or ()) > ALL_BUDGET
    }
    _fail(f"these packages export more than {ALL_BUDGET} names; trim __all__ or allowlist them", big - BIG_ALL.keys())
    _stale(BIG_ALL, big, "BIG_ALL")


def test_no_private_imports_across_packages():
    bad = {}
    for p, line, module, name, unit in _edges():
        parts = module.split(".")
        if unit != _unit(p) and (name is not None or any(_is_private(s) for s in parts[2:])):
            bad[f"{_dotted(p)} -> {module.removeprefix('decikit.')}{'.' + name if name else ''}"] = line
    _fail("import the public name instead, or allowlist the import with a reason",
          [f"{k} (line {v})" for k, v in bad.items() if k not in PRIVATE_IMPORT])
    _stale(PRIVATE_IMPORT, bad, "PRIVATE_IMPORT")


# --- layers -----------------------------------------------------------------


def test_every_top_level_package_has_a_layer():
    units = {_unit(p) for p in _modules()}
    _fail("add these to LAYERS", units - LAYER.keys())


def test_imports_only_go_down_the_layer_map():
    bad = {
        f"{_dotted(p)} -> {module.removeprefix('decikit.')} (line {line})": f"{_dotted(p)} -> {module.removeprefix('decikit.')}"
        for p, line, module, _, unit in _edges()
        if LAYER[_unit(p)] < LAYER[unit]
    }
    _fail("move the import (or the code) down a layer, or allowlist it with a reason",
          [k for k, key in bad.items() if key not in UPWARD_IMPORT])
    _stale(UPWARD_IMPORT, bad.values(), "UPWARD_IMPORT")


def test_no_import_cycles_between_packages_in_a_layer():
    graph = {}
    for p, _, _, _, unit in _edges():
        src = _unit(p)
        if src != unit and LAYER[src] == LAYER[unit]:
            graph.setdefault(src, set()).add(unit)

    def reaches(a, b, seen=()):
        return a == b or any(reaches(n, b, (*seen, a)) for n in graph.get(a, ()) if n not in seen)

    cyclic = {f"{a} -> {b}" for a, targets in graph.items() for b in targets if reaches(b, a)}
    _fail("break these import cycles, or allowlist the edges you accept in LAYER_CYCLE", cyclic - LAYER_CYCLE.keys())
    _stale(LAYER_CYCLE, cyclic, "LAYER_CYCLE")


# --- shared objects ---------------------------------------------------------


def _runner_files():
    run = ENGINE / "run"
    return [run / "engine.py", run / "engines.py", *sorted((run / "runners").glob("*.py")),
            *sorted((ENGINE / "polars").glob("*.py"))]


def _self_rooted(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return isinstance(node, ast.Name) and node.id == "self"


def _unlocked(node):
    for child in ast.iter_child_nodes(node):
        if not (isinstance(child, ast.With) and any(ast.unparse(i.context_expr) == "self._lock" for i in child.items)):
            yield child
            yield from _unlocked(child)


def _mutations(fn):
    for n in _unlocked(fn):
        if isinstance(n, (ast.Assign, ast.Delete)):
            targets = n.targets
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
            targets = [n.target]
        else:
            targets = []
        for t in targets:
            if isinstance(t, (ast.Attribute, ast.Subscript)) and _self_rooted(t):
                yield n.lineno, ast.unparse(t)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in MUTATORS
                and isinstance(n.func.value, (ast.Attribute, ast.Subscript)) and _self_rooted(n.func.value)):
            yield n.lineno, ast.unparse(n.func)


def test_runners_and_executable_keep_no_per_call_state():
    bad = {}
    for p in _runner_files():
        for cls in (n for n in ast.walk(_tree(p)) if isinstance(n, ast.ClassDef)):
            for fn in (n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
                if fn.name not in LOCKED_METHODS:
                    for line, what in _mutations(fn):
                        bad[f"{_rel(p)}::{cls.name}.{fn.name}"] = f"{what} (line {line})"
    _fail("keep per-call state in locals or the State object; only __init__ and the locked compile may write self",
          [f"{k}: {v}" for k, v in bad.items() if k not in SHARED_STATE])
    _stale(SHARED_STATE, bad, "SHARED_STATE")


# --- kernel semantics -------------------------------------------------------


def _numba_names(tree):
    return {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
            and (n.module or "").split(".")[0] == "numba" for a in n.names}


def _root(node):
    node = node.func if isinstance(node, ast.Call) else node
    while isinstance(node, ast.Attribute):
        node = node.value
    return getattr(node, "id", "")


def test_kernel_decorators_live_in_files_the_cache_salt_covers():
    from decikit.types._numba import _FILES

    salted = {_rel(p) for p in _FILES}
    bad = {}
    for p in _modules():
        if _rel(p) in salted:
            continue
        numba = _numba_names(_tree(p)) & KERNEL_DECORATORS
        for n in ast.walk(_tree(p)):
            for d in getattr(n, "decorator_list", ()):
                if _root(d) in numba:
                    bad.setdefault(_rel(p), set()).add(_root(d))
    _fail("define overloads, intrinsics, jitable helpers and type registrations under decikit/types/, "
          "or allowlist the file with the reason its edits cannot serve stale cached kernels",
          [f"{k}: {sorted(v)}" for k, v in bad.items() if k not in KERNEL_DECORATOR])
    _stale(KERNEL_DECORATOR, bad, "KERNEL_DECORATOR")


def test_cache_salt_covers_every_file_of_the_types_package():
    from decikit import __version__
    from decikit.types._numba import SALT

    types = DECIKIT / "types"
    files = sorted(types.rglob("*.py"), key=lambda p: p.relative_to(types).as_posix())
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
    assert SALT == f"{__version__}-{digest}", "SALT must hash every .py file under decikit/types/, found by walking"


# --- steps and analytics namespaces ------------------------------------------

ANALYTICS = DECIKIT / "analytics"


def _namespace(p):
    """The analytics namespace a file belongs to (`binning` for analytics/binning/_bins_step.py), or None."""
    parts = p.relative_to(DECIKIT).parts
    return parts[1] if len(parts) > 2 and parts[0] == "analytics" else None


def test_analytics_steps_live_in_a_step_module_their_namespace_exports():
    found, bad = set(), []
    for p in _modules():
        if _namespace(p) is None:
            continue
        for node in _tree(p).body:
            if isinstance(node, ast.ClassDef) and any(_root(b) == "ConfigurableStep" or ast.unparse(b).endswith(
                    ".ConfigurableStep") for b in node.bases):
                key = f"{_rel(p)}::{node.name}"
                found.add(key)
                exported = [e.value for e in _all_names(ANALYTICS / _namespace(p) / "__init__.py") or ()
                            if isinstance(e, ast.Constant)]
                if not (p.name.startswith("_") and p.name.endswith("_step.py") and node.name in exported):
                    bad.append(key)
    _fail("define each analytics step in its namespace's _<name>_step.py and add it to the namespace __all__, "
          "or allowlist it with a reason", [k for k in bad if k not in STEP_MODULE])
    _stale(STEP_MODULE, found & set(bad), "STEP_MODULE")


def test_built_in_step_tags_load_from_public_packages():
    tree = _tree(DECIKIT / "pipeline" / "steps" / "_configurable.py")
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "lazy"]
    assert calls, "ConfigurableStep.lazy({...}) not found in pipeline/steps/_configurable.py"
    paths = {k.value: v.value for c in calls for d in c.args if isinstance(d, ast.Dict) for k, v in zip(d.keys, d.values)}
    _fail("point each built-in tag at its public namespace package, not a private module",
          [f"{tag}: {path}" for tag, path in paths.items() if any(_is_private(s) for s in path.split("."))])


def test_no_private_imports_between_analytics_namespaces():
    bad = {}
    for p, line, module, name, _ in _edges():
        parts = module.split(".")
        here = _namespace(p)
        if here is None or len(parts) < 3 or parts[1] != "analytics" or _is_private(parts[2]) or parts[2] == here:
            continue
        if name is not None or any(_is_private(s) for s in parts[3:]):
            bad[f"{_dotted(p)} -> {module.removeprefix('decikit.')}{'.' + name if name else ''}"] = line
    _fail("import the other namespace's public name, or allowlist the import with a reason",
          [f"{k} (line {v})" for k, v in bad.items() if k not in NAMESPACE_PRIVATE_IMPORT])
    _stale(NAMESPACE_PRIVATE_IMPORT, bad, "NAMESPACE_PRIVATE_IMPORT")
