import threading
from collections import OrderedDict, abc, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import update_wrapper
from inspect import Parameter, signature
from types import FunctionType, MethodType, NoneType, UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Generic,
    Literal,
    NewType,
    TypeAliasType,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_overloads,
    overload,
)

if TYPE_CHECKING:
    from decikit.pipeline.steps._base import Step
    from decikit.pipeline.steps._function import FunctionStep

# Parameterized containers whose items are checked against the type arguments.
_MAPPINGS = (dict, OrderedDict, defaultdict, abc.Mapping, abc.MutableMapping)
_COLLECTIONS = (
    list,
    set,
    frozenset,
    deque,
    abc.Collection,
    abc.Sequence,
    abc.MutableSequence,
    abc.Set,
    abc.MutableSet,
)

_POSITIONAL = (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
_KEYWORD = (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)


class DispatchError(TypeError):
    """No overload accepts the arguments, or several accept them equally well."""


@dataclass(frozen=True)
class CompileProperties:
    """How a function's step compiles: set once on ``decikit_function(compile=...)``, reusable across functions.

    ``nogil`` releases the GIL in compiled code. ``suppress_checks`` silences check aliases or codes
    (such as ``"int64_overflow"``) for every step made from the function.

    >>> SAFE = CompileProperties(nogil=True, suppress_checks=("int64_overflow",))
    >>> @decikit_function(compile=SAFE)
    ... def ratio(a: float, b: float) -> float: ...
    >>> dataclasses.replace(ratio.bind(), nogil=False)      # a step of its own, overriding one field
    """

    nogil: bool = False
    suppress_checks: tuple[str, ...] = ()


F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T", bound="Step")


# ----------------------------------------------------------------------------
# Main Function
# ----------------------------------------------------------------------------

# One dispatcher per function, keyed by module and qualified name, so overloads
# only merge with overloads of the same function.
_registry: dict[tuple[str, str], "Dispatcher"] = {}


@overload
def decikit_function(
    func: F, /, *, name: str | None = None, compile: CompileProperties | None = None
) -> "Dispatcher[F, FunctionStep]": ...
@overload
def decikit_function(
    func: None = None, /, *, name: str | None = None, compile: CompileProperties | None = None
) -> "Callable[[F], Dispatcher[F, FunctionStep]]": ...
@overload
def decikit_function(
    func: None = None, /, *, name: str | None = None, bind: "Callable[..., T]", compile: CompileProperties | None = None
) -> "Callable[[F], Dispatcher[F, T]]": ...


def decikit_function(
    func: Any = None, /, *, name: str | None = None, bind: Any = None, compile: CompileProperties | None = None
) -> Any:
    """
    Register ``func`` as one overload of a function that dispatches on the types
    of its arguments.

    Every function decorated under the same name, in the same module or class,
    becomes part of one callable. A call runs the overload whose parameter
    annotations match the arguments passed, positionally or by keyword; defaults
    are not checked and unannotated parameters accept anything. When several
    overloads match, the most specific one wins regardless of definition order:
    ``bool`` over ``int``, ``int`` over ``int | None``, ``Literal["a"]`` over
    ``str`` and anything over ``Any``.

    For type checkers to see the overloads and ``bind``, write the overloads as
    ``typing.overload`` functions with bodies under a private name, then an
    implementation holding the docstring, and assign ``decikit_function`` of it to
    the public name, as in the last example. The names must differ: checkers type
    a name defined by ``def`` as that function, whatever is assigned to it later.

    Parameters
    ----------
    func : Callable, optional
        The overload to register, or the implementation of ``typing.overload``
        functions to register all of them. Left out, ``decikit_function``
        returns a decorator taking the options.
    name : str, optional
        The public name, when it differs from ``func``'s. Pickling and ``bind``
        use it.
    bind : classmethod, optional
        The ``bind`` of the step ``bind`` makes, a ``Bindable`` step such as
        ``PointsStep.bind`` (default: ``FunctionStep.bind``). ``bind`` passes the
        step's own arguments on to it. Overloads joining an existing function may
        leave it out.
    compile : CompileProperties, optional
        ``nogil`` and ``suppress_checks`` for every step made from the function;
        ``dataclasses.replace(step, nogil=...)`` overrides them on one step.

    Returns
    -------
    Dispatcher
        The callable shared by every overload of the same name.

    Raises
    ------
    DispatchError
        When called, if no overload matches the arguments, or several match and
        none of them is the most specific.
    TypeError
        If ``bind`` is not a ``Bindable`` step's ``bind``, or differs from the one
        the function was first created with.

    Notes
    -----
    Matching follows ``isinstance``, so ``float`` does not accept an ``int``. The
    annotations understood are:

    - classes, including ABCs and runtime-checkable protocols, ``Any`` and ``None``
    - ``X | Y``, ``Optional[X]``, ``Literal[...]`` and ``type[X]``
    - ``list[X]``, ``set[X]``, ``dict[K, V]``, ``tuple[X, ...]``, ``tuple[X, Y]``
      and their ``collections.abc`` counterparts, whose items are each checked
    - other parameterized generics, such as ``Callable[...]``, which are checked
      against their origin class only
    - ``TypeVar`` (by its bound or constraints), ``NewType``, ``Annotated`` and
      ``type`` aliases

    Annotations are resolved on the first call, so they may be strings or refer
    to names defined further down the module, including the enclosing class.

    Examples
    --------
    >>> @decikit_function
    ... def describe(value: int) -> str:
    ...     return "integer"
    >>> @decikit_function
    ... def describe(value: float | None) -> str:
    ...     return "float or missing"
    >>> describe(1), describe(0.5), describe(None)
    ('integer', 'float or missing', 'float or missing')

    With ``typing.overload``:

    >>> @overload
    ... def _half(value: float) -> float:
    ...     return value / 2
    >>> @overload
    ... def _half(value: str) -> str:
    ...     return value[: len(value) // 2]
    >>> def _half(value):
    ...     "Half of ``value``."
    >>> half = decikit_function(_half, name="half")
    >>> half(3.0), half("abcd")
    (1.5, 'ab')

    With ``bind=``, ``bind`` makes another kind of step:

    >>> @decikit_function(bind=PointsStep.bind)
    ... def points(scorecard: dict[str, ScoredBins], record: dict) -> float: ...
    >>> card = points.bind(scorecard={"age": age_bins})      # PointsStep.bind(points, scorecard=...)
    """
    if func is None:
        return lambda f: decikit_function(f, name=name, bind=bind, compile=compile)
    if bind is not None:
        _check_bind(bind)
    if not isinstance(func, FunctionType):
        raise TypeError(f"decikit_function can only decorate functions, not {func!r}")
    qualname = func.__qualname__
    if name is not None:
        qualname = qualname.removesuffix(func.__name__) + name
    key = (func.__module__, qualname)
    if (existing := _registry.get(key)) is None:
        existing = _registry[key] = Dispatcher(func, qualname, bind, compile)
    elif bind is not None and bind != existing._step_bind():
        raise TypeError(f"{qualname} binds with {existing._step_bind().__qualname__}; "
                        f"an overload can't change it to {bind.__qualname__}")
    elif compile is not None and compile != existing.compile:
        raise TypeError(f"{qualname} compiles with {existing.compile}; an overload can't change it to {compile}")
    for function in get_overloads(func) or [func]:
        existing.register(function)
    return existing


def _check_bind(bind: Any) -> None:
    from decikit.pipeline.steps._base import Bindable

    owner = getattr(bind, "__self__", None)
    if not (isinstance(owner, type) and issubclass(owner, Bindable) and getattr(bind, "__name__", None) == "bind"):
        raise TypeError(f"decikit_function(bind=...) takes a Bindable step's bind, e.g. PointsStep.bind, not {bind!r}")


# ----------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------


class Dispatcher(Generic[F, T]):
    """
    A callable that runs whichever of its overloads matches the arguments.

    Created by ``decikit_function``; it takes the docstring of the first overload,
    or of the ``typing.overload`` implementation. Use ``register`` to add an
    overload defined under another name, ``overloads`` to list them and ``bind``
    to make a pipeline step.

    ``bind`` makes the step ``decikit_function(bind=...)`` named: a new one per
    call, while this object, holding the overloads, is one per function.
    """

    # Set from the function passed to ``decikit_function`` and ``name``.
    __name__: str
    __qualname__: str
    __wrapped__: Callable[..., Any]

    def __init__(self, func: Callable[..., Any], qualname: str, bind: Callable[..., Any] | None = None,
                 compile: CompileProperties | None = None) -> None:
        update_wrapper(self, func)  # pyright: ignore[reportArgumentType]
        self.__qualname__ = qualname
        self.__name__ = qualname.rpartition(".")[2]
        self._overloads: list[_Overload] = []
        self._pending: list[Callable[..., Any]] = []
        self._lock = threading.RLock()
        self._bind = bind
        self.compile = compile or CompileProperties()

    def register(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """Add ``func`` as an overload and return it unchanged."""
        with self._lock:
            self._pending.append(func)
        return func

    @property
    def overloads(self) -> tuple[Callable[..., Any], ...]:
        """The registered overloads, in definition order."""
        return tuple(overload.function for overload in self._resolve())

    def bind(self, name: str | None = None, /, **kwargs: Any) -> T:
        """
        A pipeline step of this function, made by the step's own ``bind``.

        ``kwargs`` are the function's own arguments, passed to the step's ``bind``.
        The one positional argument is the step's name (default: the function's),
        which is how two uses of one function stay apart, and being positional-only
        it never clashes with an argument called ``name``. The ``suppress_checks`` of
        ``decikit_function(compile=...)`` is set on the step.

        >>> strict = credit_score.bind(base_score=600)   # FunctionStep.bind(credit_score, base_score=600)
        >>> pd_dev = probability_default.bind("pd_dev", credit_score=input("score"))
        >>> card = points.bind("card", scorecard=age_bins)
        """
        made = self._step_bind()(self, **kwargs)
        return made._with_fields(name=name, suppress_checks=self.compile.suppress_checks or None)

    def _step_bind(self) -> Callable[..., Any]:
        if self._bind is not None:
            return self._bind
        # Imported on use: ``decikit.pipeline`` itself imports from ``_utils``.
        from decikit.pipeline.steps._function import FunctionStep

        return FunctionStep.bind

    if TYPE_CHECKING:
        # The wrapped function's own signature, so checkers see its overloads.
        # A property, because ty binds ``self`` into a plain ``__call__: F``.
        # Pyright then can't tell ``self`` is callable where it's passed as one.
        @property
        def __call__(self) -> F: ...
    else:

        def __call__(self, /, *args: Any, **kwargs: Any) -> Any:
            matches = [
                (overload, annotations)
                for overload in self._resolve()
                if (annotations := overload.match(args, kwargs)) is not None
            ]
            if len(matches) == 1:
                return matches[0][0].function(*args, **kwargs)

            # Of several matches, the winner must be at least as specific as
            # every other one for every argument.
            best = [
                overload
                for overload, annotations in matches
                if all(
                    all(map(_is_subtype, annotations, other)) for _, other in matches
                )
            ]
            if len(best) == 1:
                return best[0].function(*args, **kwargs)
            raise self._error(args, kwargs, [overload for overload, _ in matches])

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        # Bind like a plain function, so overloads can be methods.
        if instance is None:
            return self
        return MethodType(self, instance)  # pyright: ignore[reportArgumentType]

    def __reduce__(self) -> str:
        # Pickle by reference, like a plain function.
        return self.__qualname__

    def __repr__(self) -> str:
        return f"<decikit_function {self.__module__}.{self.__qualname__}>"

    def _resolve(self) -> list["_Overload"]:
        if self._pending:
            with self._lock:
                while self._pending:
                    overload = _Overload(self._pending[0])
                    # Redefining an overload, by re-running a notebook cell or
                    # reloading a module, replaces it rather than duplicating it.
                    self._overloads = [
                        *(o for o in self._overloads if o.key != overload.key),
                        overload,
                    ]
                    del self._pending[0]
        return self._overloads

    def _error(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], matches: list["_Overload"]
    ) -> DispatchError:
        arguments = [_type_name(type(value)) for value in args]
        arguments += [
            f"{name}={_type_name(type(value))}" for name, value in kwargs.items()
        ]
        call = f"{self.__qualname__}({', '.join(arguments)})"
        if matches:
            heading = (
                f"Ambiguous call {call}; no matching overload is the most specific:"
            )
        else:
            heading = f"No overload matches the call {call}; the overloads are:"
        lines = [
            f"    {self.__qualname__}{overload.signature}"
            for overload in matches or self._overloads
        ]
        return DispatchError("\n".join([heading, *lines]))


class _Overload:
    """A registered function and the annotations of its parameters."""

    def __init__(self, function: Callable[..., Any]) -> None:
        try:
            self.signature = signature(function, eval_str=True)
        except Exception as error:
            error.add_note(f"While resolving the annotations of {function!r}")
            raise
        parameters = self.signature.parameters.values()
        self.function = function
        # Overloads with the same parameters are redefinitions of one another.
        self.key = tuple((p.name, p.kind, p.annotation) for p in parameters)
        self.positional = [_annotation(p) for p in parameters if p.kind in _POSITIONAL]
        self.keyword = {
            p.name: _annotation(p) for p in parameters if p.kind in _KEYWORD
        }
        self.var_positional = next(
            (_annotation(p) for p in parameters if p.kind is Parameter.VAR_POSITIONAL),
            None,
        )
        self.var_keyword = next(
            (_annotation(p) for p in parameters if p.kind is Parameter.VAR_KEYWORD),
            None,
        )

    def match(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any] | None:
        """The annotation each argument binds to, or ``None`` if they don't fit."""
        try:
            self.signature.bind(*args, **kwargs)
        except TypeError:
            return None
        annotations = [
            self.positional[i] if i < len(self.positional) else self.var_positional
            for i in range(len(args))
        ]
        annotations += [self.keyword.get(name, self.var_keyword) for name in kwargs]
        if all(map(_matches, [*args, *kwargs.values()], annotations)):
            return annotations
        return None


# ----------------------------------------------------------------------------
# Type Matching
# ----------------------------------------------------------------------------


def _matches(value: Any, annotation: Any) -> bool:
    """Whether ``value`` is an instance of ``annotation``."""
    annotation = unwrap(annotation)
    if annotation is Any:
        return True
    if (members := alternatives(annotation)) is not None:
        return any(_matches(value, member) for member in members)

    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        # Compare types too: ``True == 1``, but ``True`` is not ``Literal[1]``.
        return any(
            type(value) is type(literal) and value == literal for literal in args
        )

    cls = origin or annotation
    if not isinstance(cls, type):
        raise TypeError(f"decikit_function cannot dispatch on {annotation!r}")
    if not isinstance(value, cls):
        return False
    if not args:
        return True
    if origin is type:
        return _is_subtype(value, args[0])
    if origin is tuple:
        if args[-1] is Ellipsis:
            return all(_matches(item, args[0]) for item in value)
        return len(value) == len(args) and all(map(_matches, value, args))
    if origin in _MAPPINGS and len(args) == 2:
        return all(
            _matches(k, args[0]) and _matches(v, args[1]) for k, v in value.items()
        )
    if origin in _COLLECTIONS and len(args) == 1:
        return all(_matches(item, args[0]) for item in value)
    # Other generics, such as ``Callable[...]`` or ``Iterator[X]``, can't be
    # checked further without calling or consuming the value.
    return True


def _is_subtype(sub: Any, sup: Any) -> bool:
    """
    Whether every value matching ``sub`` also matches ``sup``.

    Only used to rank overloads that both match a call, so answering ``False``
    when unsure is safe: at worst the call is reported as ambiguous.
    """
    sub, sup = unwrap(sub), unwrap(sup)
    if sup is Any or sup is object or sub == sup:
        return True

    if (members := alternatives(sub)) is not None:
        return all(_is_subtype(member, sup) for member in members)
    if (members := alternatives(sup)) is not None:
        return any(_is_subtype(sub, member) for member in members)

    sub_origin, sup_origin = get_origin(sub), get_origin(sup)
    if sub_origin is Literal:
        return all(_matches(literal, sup) for literal in get_args(sub))
    if sup_origin is Literal:
        return False

    sub_cls, sup_cls = sub_origin or sub, sup_origin or sup
    if not (
        isinstance(sub_cls, type)
        and isinstance(sup_cls, type)
        and issubclass(sub_cls, sup_cls)
    ):
        return False
    sub_args, sup_args = get_args(sub), get_args(sup)
    if not sup_args:
        return True
    return len(sub_args) == len(sup_args) and all(map(_is_subtype, sub_args, sup_args))


def unwrap(annotation: Any) -> Any:
    """Reduce aliases and wrappers to the annotation they stand for."""
    while True:
        if annotation is None:
            return NoneType
        origin = get_origin(annotation)
        if origin is Annotated:
            annotation = get_args(annotation)[0]
        elif isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif isinstance(origin, TypeAliasType):
            # A subscripted generic alias; its type parameters fall back to
            # their bounds.
            annotation = origin.__value__
        elif isinstance(annotation, NewType):
            annotation = annotation.__supertype__
        elif isinstance(annotation, TypeVar) and not annotation.__constraints__:
            annotation = annotation.__bound__ or Any
        else:
            return annotation


def alternatives(annotation: Any) -> tuple[Any, ...] | None:
    """The alternatives of a union or a constrained ``TypeVar``, else ``None``."""
    if isinstance(annotation, TypeVar) and annotation.__constraints__:
        return annotation.__constraints__
    if get_origin(annotation) in (Union, UnionType):
        return get_args(annotation)
    return None


def _annotation(parameter: Parameter) -> Any:
    return Any if parameter.annotation is Parameter.empty else parameter.annotation


def _type_name(cls: type) -> str:
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"
