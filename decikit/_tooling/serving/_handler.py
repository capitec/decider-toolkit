from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import pkgutil
import sys
import threading
import typing as t
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import polars as pl
from pydantic_core import to_json

import decikit.exceptions as exc
from decikit._tooling.serving._errors import (InputParsingError, OutputFormattingError, UnsupportedAcceptError,
                                     UnsupportedContentTypeError)
from decikit._settings import get_settings
from decikit._utils.project import src_paths
from decikit.pipeline.config import ConfigStore, Version
from decikit.pipeline import Engine, Executable, FusedEngine, NumbaEngine
from decikit.pipeline._engine.run.state import input_rules, level_inputs
from decikit.pipeline._engine.run.zones import row_steps_only
from decikit.pipeline._engine.run.loose import rows_frame
from decikit.pipeline.ir import base_annotation, has_optional_key
from decikit.pipeline.steps import ConfigurableStep, Step
from decikit.types.nested import Columnar, struct_item
from ._format import DEFAULT_OUTPUT_FORMATTERS, Response, negotiate, printable
from ._parse import DEFAULT_INPUT_HANDLERS, coerce_frame, coerce_record, dummy, has_date, has_nested_datetime, media_type


class Live(t.NamedTuple):
    """A built config version: what one request scores against."""

    version: Version
    executable: Executable
    params: dict[str, t.Any] | None
    dates: t.Mapping[str, t.Any] = MappingProxyType({})
    # Also the inputs with `NotRequired` keys, which a frame needs validated and a record does not.
    frame_inputs: t.Mapping[str, t.Any] = MappingProxyType({})
    # Whether a zone-aware timestamp keeps its offset. A pipeline with a frame step runs a record through a polars
    # frame, which turns every offset into UTC, so a frame of the request is given the same.
    zones: bool = True
    # The inputs that may hold a `datetime` below the top level, where a record can mix naive and aware ones.
    nested: frozenset[str] = frozenset()
    # The inputs read as text, which a CSV body is parsed with: inferred, the code "0071" would arrive as the int 71.
    text: frozenset[str] = frozenset()


def _json_fallback(value: t.Any) -> str:
    # A Decimal or Currency goes out as its digits in a string, as pydantic writes a decimal.Decimal.
    from decikit.types.decimal import Decimal

    if isinstance(value, Decimal):
        return str(Decimal.from_raw(value.raw, value.scale))
    if isinstance(value, np.generic):  # a numpy number a Python step put in a dict
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


_HOOKS = ("init_fn", "input_fn", "process_fn", "shutdown_fn", "output_fn", "warm_fn", "pipeline_fn")


@dataclass
class RequestHandler:
    """Serves a pipeline from code with params and `ConfigurableStep` documents from a config store.

    `pipeline` is a `Step`, or a function returning one, or the import path of
    either (`"myapp.pipeline:build"`). Each argument of the function names a
    key of the config version; that document is loaded with
    `ConfigurableStep.load` and passed in. The version's `"params"` document
    is the params document every request runs with.

    Config changes are explicit: `stage(version)` binds a version with
    `engine` (`FusedEngine()` unless given; an `Engine` or its tag) and warms it off the request
    path, `activate()` swaps it in atomically, `rollback()` goes back to the
    previous one. Errors propagate to the caller, and the
    active version keeps serving. `POST /invocations` with a JSON object
    scores one record; a JSON array, JSONL, CSV, Parquet or Arrow IPC body
    runs as a frame. Send one record as JSON: Arrow IPC costs more to encode
    and decode than the pipeline takes to run.

    Override any `*_fn` method in a `Handler` subclass in `inference.py` to
    change how requests are parsed, scored or formatted. The hooks are plain
    methods, not coroutines; one defined with `async def` is rejected when the
    class is created. `run(record_or_frame)` is the in-process entry. JSON dates arrive as
    ISO strings and are converted to the pipeline's declared `date` and
    `datetime` inputs, including inside `list[date]`, `date | None` and
    TypedDict fields (`accounts: list[Account]`); a bare `dict` is left as sent.

    `stage` warms a version by scoring `sample_request` (a JSON file, by
    default `sample_request.json` in `code_path`) if it exists, else a
    synthetic record; override `warm_fn` to warm another way.

    Examples
    --------
    ```python
    # myapp/pipeline.py
    def build(tree: ConfigurableStep) -> Step:      # the version's "tree" document
        return flow(prepare, tree, decide, name="credit")

    store = JsonFileStore(basepath="configs")
    store.create_version({"tree": tree_doc, "params": {"credit": {"decide": {"cut": 0.7}}}})

    handler = RequestHandler(store, "myapp.pipeline:build")
    handler.stage()          # latest version; or stage("1.2.0")
    handler.activate()
    handler.rollback()       # back to the previously active version

    # or serve it: DECIKIT_API__PIPELINE=myapp.pipeline:build, then
    # uvicorn --factory decikit._tooling.serving._servers.starlette:create_app
    ```
    """

    store: ConfigStore
    pipeline: t.Any = "pipeline:build"
    engine: Engine | str = field(default_factory=FusedEngine)
    sample_request: str | None = None
    _active: Live | None = field(default=None, init=False, repr=False)
    _staged: Live | None = field(default=None, init=False, repr=False)
    _history: list[Live] = field(default_factory=list, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self):
        if isinstance(self.engine, str):
            self.engine = Engine.resolve(self.engine)()
        check_serving_engine(self.engine)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in _HOOKS:
            if inspect.iscoroutinefunction(getattr(cls, name)):
                raise TypeError(f"{cls.__name__}.{name} is `async def`, but the handler hooks are synchronous; "
                                f"remove `async`/`await` from it.")

    @property
    def active(self) -> Version | None:
        """The version requests are scored against, once one is activated."""
        live = self._active
        return live.version if live is not None else None

    @property
    def staged(self) -> Version | None:
        """The version `activate()` would switch to."""
        live = self._staged
        return live.version if live is not None else None

    def stage(self, version: str | Version | None = None) -> Version:
        """Build and warm `version` (default: the store's latest) without serving it.

        Examples
        --------
        ```python
        handler.stage("1.3.0")
        handler.activate()
        ```
        """
        with self._lock:
            if version is None:
                version = self.store.latest_version()
                if version is None:
                    raise RuntimeError("the config store has no versions to stage.")
            versioned = self.store.read(version)
            exe = self.engine.bind(self.pipeline_fn(versioned.config))
            # Builds the kernels now, so a strict refusal raises here and is not blamed on the warm-up sample.
            exe.fallbacks()
            params = versioned.config.get("params")
            if get_settings().build.warn_shadowed_tables:
                exe.warn_shadowed_tables(params)
            self.warm_fn(exe, params)
            dates = _dates(exe)
            self._staged = Live(versioned.version, exe, params, dates, _dates(exe, has_optional_key),
                                row_steps_only(exe.plan), _nested(dates), _text(exe))
            return versioned.version

    def activate(self) -> Version:
        """Serve the staged version; the one it replaces is kept for `rollback()`.

        Examples
        --------
        ```python
        handler.stage()
        handler.activate()   # Version(1, 3, 0), now answering requests
        ```
        """
        with self._lock:
            if self._staged is None:
                raise RuntimeError("nothing staged; call stage() before activate().")
            if self._active is not None:
                # ponytail: history is unbounded; cap it if versions are activated often in one process.
                self._history.append(self._active)
            self._active, self._staged = self._staged, None
            return self._active.version

    def rollback(self) -> Version:
        """Serve the previously active version again.

        Examples
        --------
        ```python
        handler.rollback()   # Version(1, 2, 0)
        ```
        """
        with self._lock:
            if not self._history:
                raise RuntimeError("no previously active version to roll back to.")
            self._active = self._history.pop()
            return self._active.version

    def init_fn(self):
        self.stage()
        self.activate()

    def pipeline_fn(self, config: dict[str, t.Any]) -> Step:
        if _is_inline_flow(self.pipeline):
            from decikit.pipeline.steps.flowfile import load_flow

            return load_flow(json.loads(self.pipeline), documents=config,
                             project_dir=get_settings().api.code_path)
        if _is_flow_file(self.pipeline):
            from decikit.pipeline.steps.flowfile import load_flow

            return load_flow(self.pipeline, documents=config)
        target = pkgutil.resolve_name(self.pipeline) if isinstance(self.pipeline, str) else self.pipeline
        if isinstance(target, Step):
            return target
        docs = {}
        for name, p in inspect.signature(target).parameters.items():
            if name in config:
                docs[name] = ConfigurableStep.load(config[name])
            elif p.default is p.empty:
                raise KeyError(f"the config version has no {name!r} document for argument {name!r} of {self.pipeline!r}")
        return target(**docs)

    def module_fn(self) -> Live:
        # Read once per request, so one request never mixes two versions.
        live = self._active
        if live is None:
            raise RuntimeError("no config version is active; call stage() then activate().")
        return live

    def input_fn(self, data: bytes, content_type: str) -> dict[str, t.Any] | pl.DataFrame:
        kind, params = media_type(content_type)
        handler = DEFAULT_INPUT_HANDLERS.get(kind)
        if handler is None:
            raise UnsupportedContentTypeError(f"Unsupported content type: {content_type!r}")
        if params.get("charset", "utf-8").lower() not in ("utf-8", "utf8"):
            raise UnsupportedContentTypeError(f"Unsupported charset in content type {content_type!r}: send UTF-8")
        live = self._active
        # A version activated before the run refuses a column whose type it changed.
        try:
            return handler(data, text=live.text) if kind == "text/csv" and live is not None else handler(data)
        except Exception as e:
            raise InputParsingError(str(e))

    def output_fn(self, output: dict[str, t.Any] | pl.DataFrame, accept: str) -> Response:
        key = negotiate(accept)
        if key is None:
            raise UnsupportedAcceptError(f"Unsupported Accept type: {accept!r}")
        if isinstance(output, dict):
            if key == "application/json":
                return Response(to_json(output, fallback=_json_fallback, inf_nan_mode="null"), "application/json")
            output = rows_frame([output])
        content_type, write = DEFAULT_OUTPUT_FORMATTERS[key]
        try:
            return Response(write(printable(output)), content_type)
        except Exception as e:
            raise OutputFormattingError(str(e))

    def run(self, request: dict[str, t.Any] | pl.DataFrame) -> dict[str, t.Any] | pl.DataFrame:
        """Run a record (a `dict`) or a frame through the active version, as a request would be.

        Date strings in the record or frame are converted to the pipeline's declared
        `date` and `datetime` inputs, so a parsed JSON body can be passed as it is.
        The active version is read once, so one call never mixes two versions.

        Examples
        --------
        ```python
        handler.run({"income": 1000, "debt": 250, "applied_on": "2026-01-15"})
        handler.run(pl.DataFrame({"income": [1000], "debt": [250], "applied_on": ["2026-01-15"]}))
        ```
        """
        live = self.module_fn()
        if isinstance(request, dict):
            return live.executable.run(coerce_record(request, live.dates, live.nested), live.params)
        return live.executable.run(coerce_frame(request, live.frame_inputs, live.zones), live.params)

    def process_fn(self, data: bytes, accept: str, content_type: str) -> Response:
        # Not `self.run`: `run` is no hook, and a subclass's own `run` must not change what a request does.
        return self.output_fn(RequestHandler.run(self, self.input_fn(data, content_type)), accept)

    def warm_fn(self, executable: Executable, params: t.Any) -> None:
        # One record through both paths compiles every kernel before a request needs it.
        sample = self.sample_request if self.sample_request and os.path.exists(self.sample_request) else None
        if sample:
            hint = (f"Fix {sample} so it is a request this pipeline answers. Dates inside a bare `dict` input "
                    f"stay strings; annotate it as a TypedDict with `date` fields to have them converted.")
        else:
            record = {v.name: dummy(v.annotation) for v in _inputs(executable)}
            where = self.sample_request or "a JSON file passed as RequestHandler(sample_request=...)"
            hint = (f"The synthetic inputs {record!r} don't suit this pipeline; put a representative request "
                    f"in {where} and staging warms with it instead.")
        try:
            if sample:
                with open(sample) as f:
                    dates = _dates(executable)
                    record = coerce_record(json.load(f), dates, _nested(dates))
            executable.run(record, params)
            executable.run(rows_frame([record]), params)
        except (exc.ParamsError, exc.StrictCompileError):
            raise
        except Exception as e:
            raise exc.DecikitError(f"warm-up failed with {type(e).__name__}: {e}. {hint}") from e

    def shutdown_fn(self):
        pass


def check_serving_engine(engine: Engine) -> None:
    if not isinstance(engine, NumbaEngine):
        tags = ", ".join(tag for tag, c in Engine.registered().items() if issubclass(c, NumbaEngine))
        raise exc.EngineError(f"serving cannot run on the {engine.type!r} engine; serving runs on a numba "
                              f"engine ({tags}). The polars engine is for batch runs.")


def _inputs(exe: Executable) -> list:
    return list(exe.plan.inputs)


def _dates(exe: Executable, also: t.Callable[[t.Any], bool] = lambda _: False) -> dict[str, t.Any]:
    return {v.name: _as_sent(v.annotation) for v in _inputs(exe) if has_date(v.annotation) or also(v.annotation)}


def _nested(dates: t.Mapping[str, t.Any]) -> frozenset[str]:
    return frozenset(n for n, a in dates.items() if has_nested_datetime(a))


def _text(exe: Executable) -> frozenset[str]:
    # A column a scorecard's text levels read stays inferred: as text, its special code -999 would silently score the
    # default. A step that reads it as well refuses a number there.
    rules, levels = input_rules(exe.plan), level_inputs(exe.plan)
    return frozenset(v.name for v in exe.plan.versions
                     if v.producer is None and v.id not in levels and str in (rules[v.id].takes or ()))


def _as_sent(annotation: t.Any) -> t.Any:
    # What pydantic can validate: a `Struct[Item]` input arrives as Item's dict, a `Columnar[Item]` as a list of them.
    base = base_annotation(annotation)
    if t.get_origin(base) is Columnar:
        return list[t.get_args(base)[0]]
    return struct_item(base) or annotation


def _is_inline_flow(pipeline: t.Any) -> bool:
    return isinstance(pipeline, str) and pipeline.lstrip().startswith("{")


def _is_flow_file(pipeline: t.Any) -> bool:
    return isinstance(pipeline, str) and pipeline.endswith((".yaml", ".yml", ".json"))


def construct_handler_from_settings() -> RequestHandler:
    """The handler `settings.api` describes: `Handler` from `inference.py` in `code_path` if there is one."""
    settings = get_settings()

    code_path = os.path.abspath(settings.api.code_path)
    # First, even when PYTHONPATH already lists it behind another project with its own pipeline.py.
    # A project directory that is itself a package resolves from its parent, so put that on the
    # path too (for the flat `decikit template` layout, `code_path` is the package directory), and so
    # does `code_path/src` for the `--src` layout.
    for path in (*src_paths(code_path), os.path.dirname(code_path), code_path):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    pipeline = settings.api.pipeline
    if _is_inline_flow(pipeline):
        print("decikit: pipeline from inline flow JSON", file=sys.stderr)
    elif _is_flow_file(pipeline):
        pipeline = os.path.join(code_path, pipeline)
        print(f"decikit: pipeline from flow file {pipeline}", file=sys.stderr)
    else:
        pipeline_module = importlib.import_module(pipeline.partition(":")[0])
        # Shows a pipeline imported from the wrong project before it serves the wrong answers.
        print(f"decikit: pipeline {pipeline} from {pipeline_module.__file__}", file=sys.stderr)
    module_name, _, class_name = settings.api.handler.partition(":")
    constructor = RequestHandler
    try:
        found = importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:  # a missing parent package of a dotted name
        found = False
    if found:
        handler_module = importlib.import_module(module_name)
        constructor = getattr(handler_module, class_name, None)
        if constructor is None:
            raise AttributeError(
                f"{handler_module.__file__} has no {class_name!r}; define `class {class_name}(RequestHandler)` "
                f"there, or point DECIKIT_API__HANDLER at the module:class that holds your handler.")
        print(f"decikit: handler {settings.api.handler} from {handler_module.__file__}", file=sys.stderr)
    engine = Engine.resolve(settings.api.engine.type).model_validate(settings.api.engine.model_dump())
    return constructor(settings.config.get(), pipeline, engine,
                       sample_request=os.path.join(code_path, "sample_request.json"))
