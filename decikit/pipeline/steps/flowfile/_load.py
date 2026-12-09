from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import pkgutil
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

from pydantic import ValidationError

from decikit.exceptions import WiringError
from decikit._utils.optional_imports import wrap_import_errors
from decikit._utils.suggest import hint
from decikit.pipeline.steps._base import Step, as_step
from decikit.pipeline.steps._branch import _column_condition
from decikit.pipeline.steps._configurable import ConfigurableStep
from decikit.pipeline.steps._sequential import flow

from decikit.pipeline.steps.flowfile._schema import ExprCondition, Node, RootDoc

_EXTS = ("yaml", "yml", "json")


@dataclasses.dataclass
class _Context:
    project_dir: Path
    root_components: str | None
    components_index: dict[str, Any]
    documents: Mapping[str, Any]
    documents_index: set
    chain: tuple = ()
    cache: dict = dataclasses.field(default_factory=dict)
    file_cache: dict = dataclasses.field(default_factory=dict)

    def push(self, name: str) -> "_Context":
        return dataclasses.replace(self, chain=(*self.chain, name))

    def build_list(self, nodes: Sequence[dict], loc: str) -> list:
        return [self.build_node(n, f"{loc}[{i}]") for i, n in enumerate(nodes)]

    def flow_or_single(self, nodes: Sequence[dict], loc: str) -> Step:
        built = self.build_list(nodes, loc)
        return built[0] if len(built) == 1 else flow(*built)

    def build_node(self, raw: Any, loc: str) -> Step:
        if not isinstance(raw, Mapping):
            raise WiringError(f"{loc}: a node must be a mapping, got {raw!r}")
        kinds = Node.registered()
        present = [k for k in kinds if k in raw]
        if len(present) != 1:
            raise WiringError(f"{loc}: a node needs exactly one of {'/'.join(kinds)}, got {present or 'none'}")
        return _validate(kinds[present[0]], raw, loc).build(loc, self)

    def resolve_name(self, name: str, loc: str) -> Step:
        if name in self.cache:
            return self.cache[name]
        in_components, in_documents = name in self.components_index, name in self.documents_index
        if in_components and in_documents:
            raise WiringError(f"{loc}: step {name!r} is defined in both components and documents")
        if in_components:
            built = as_step(self.components_index[name])
        elif in_documents:
            built = ConfigurableStep.load(self.documents[name])
        else:
            names = [*self.components_index, *self.documents_index]
            raise WiringError(f"{loc}: unknown step {name!r}.{hint(name, names)}")
        self.cache[name] = built
        return built

    def resolve_condition(self, raw: Any, node_name: str, suffix: str, loc: str) -> Any:
        if isinstance(raw, ExprCondition):
            from decikit.analytics.trees import expr_condition

            return expr_condition(raw.expr, name=f"{node_name}_{suffix}", feature_types=raw.feature_types)
        if raw in self.components_index:
            return self.resolve_name(raw, loc)
        return _column_condition(raw)

    def flow_files(self, name: str) -> list[Path]:
        return [p for ext in _EXTS if (p := self.project_dir / "flows" / f"{name}.{ext}").exists()]

    def flow_reference(self, name: str, matches: list, loc: str) -> Step:
        if not matches:
            raise WiringError(f"{loc}: flow {name!r} has no inline steps and no flows/{name}.yaml|.yml|.json")
        if len(matches) > 1:
            raise WiringError(f"{loc}: flow {name!r} matches more than one file: {matches}")
        if name in self.chain:
            raise WiringError(f"{loc}: flow reference cycle: {' -> '.join((*self.chain, name))}")
        file_path = matches[0]
        if file_path not in self.file_cache:
            self.file_cache[file_path] = read_flow(file_path)
        sub = _validate(RootDoc, self.file_cache[file_path], str(file_path))
        if sub.flow != name:
            raise WiringError(f"{file_path}: declares flow {sub.flow!r}, expected {name!r}")
        if sub.components is not None and sub.components != self.root_components:
            raise WiringError(
                f"{file_path}: components {sub.components!r} does not match the root's {self.root_components!r}"
            )
        built = self.push(name).build_list(sub.steps, f"{file_path}: steps")
        return flow(*built, name=name, id=sub.id, suppress_checks=sub.suppress_checks)


def load_flow(path: str | Path | Mapping[str, Any], *, components: str | ModuleType | None = None,
              documents: Mapping[str, Any] | None = None, project_dir: str | Path | None = None) -> Step:
    """Load a flow file into the same `Step` tree `flow`/`branch`/`loop` would build by hand.

    `components` names (or is) the module or package whose public functions
    and `Step` instances a `step:` node can reference by name; it defaults to
    the file's own `components:` key. `documents` maps a name to a parsed
    tree, table or scorecard document that `step:` can reference instead.
    `path` may also be the parsed flow itself, a mapping, in which case `project_dir`
    is where `flows/` and relative components resolve from (default: the working directory).

    Examples
    --------
    ```python
    # flow.yaml: {flow: credit, steps: [{step: approved}]}
    load_flow("flow.yaml", components="credit_risk.steps")
    ```
    """
    if isinstance(path, Mapping):
        raw, path = path, Path(project_dir or Path.cwd()) / "<inline flow>"
    else:
        path = Path(path)
        raw = read_flow(path)
    root = _validate(RootDoc, raw, str(path))
    project_dir = Path(project_dir) if project_dir else path.parent.parent if path.parent.name == "flows" else path.parent
    documents = documents or {}
    components = components if components is not None else root.components
    if isinstance(components, str):
        components = importlib.import_module(components)
    ctx = _Context(
        project_dir=project_dir,
        root_components=components and components.__name__,
        components_index=_index(components),
        documents=documents,
        documents_index={n for n, d in documents.items() if n != "params" and isinstance(d, Mapping) and "type" in d},
        chain=(root.flow,),
    )
    built = ctx.build_list(root.steps, f"{path}: steps")
    return flow(*built, name=root.flow, id=root.id, suppress_checks=root.suppress_checks)


def _validate(model: type, raw: Any, loc: str) -> Any:
    try:
        return model.model_validate(raw)
    except ValidationError as e:
        raise WiringError(f"{loc}: {e}") from e


def read_flow(path: Path) -> Any:
    """Read a flow file (YAML or JSON) into its raw dict, without building steps.

    Examples
    --------
    ```python
    read_flow(Path("flows/credit.yaml"))["flow"]  # "credit"
    ```
    """
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text)
    with wrap_import_errors("yaml"):
        import yaml
    return yaml.safe_load(text)


def components(module: ModuleType | None) -> dict[str, Any]:
    """The steps and step functions a components module (and its submodules) defines, by name.

    Examples
    --------
    ```python
    import my_project.components
    components(my_project.components)["full_limit"]
    ```
    """
    if module is None:
        return {}
    modules = [module]
    if hasattr(module, "__path__"):
        modules += [importlib.import_module(info.name)
                    for info in pkgutil.walk_packages(module.__path__, module.__name__ + ".")]
    found: dict[str, tuple] = {}
    for mod in modules:
        for key, obj in vars(mod).items():
            if key.startswith("_"):
                continue
            if isinstance(obj, Step):
                name = obj.name
            elif inspect.isfunction(obj) and obj.__module__ == mod.__name__:
                name = obj.__name__
            else:
                continue
            if name is None:
                continue
            if name in found and found[name][0] is not obj:
                raise WiringError(f"component {name!r} is defined in both {found[name][1]} and {mod.__name__}")
            found[name] = (obj, mod.__name__)
    return {name: obj for name, (obj, _) in found.items()}


_index = components  # load_flow's `components` parameter shadows the function
