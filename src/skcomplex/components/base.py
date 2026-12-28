"""Define the abstract base of every component of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
from types import NoneType, UnionType
from typing import Annotated, ClassVar, Self, TypeAliasType, Union, cast, get_args, get_origin

import numpy as np
from sage.all__sagemath_symbolics import RR
from sklearn.base import BaseEstimator

from .._tags import SystemTags, Tags
from ..base import _BaseEstimator
from ..enums import ElementKind, SymmetryKind
from ..errors import LabelError, ValidationError
from ..types import TENSOR_DIMENSIONS, Declaration, MatrixGroup, PerMember, PowerSeries, Role, WienerProcess

KEYWORD_KINDS = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
MATRIX_AXES = 2
ROLE_CONTAINERS = (tuple, list, Sequence, Mapping, dict)
STATE_ROLES = ('position', 'site', 'direction', 'phase', 'velocity', None)
HIDDEN_FIELDS = ('kind', 'domain_tag')

__all__: list[str] = [
    'BaseComponent',
]


type _Declaration = _State | _Constant | _RoleBinding


@dataclass(frozen=True)
class _Constant:
    """A constant of an element or an interaction."""

    domain: object = RR
    vector: bool = False
    per: str | None = None
    adaptive: bool = False
    bounds: tuple[float, float] | None = None
    shape: tuple[str, ...] | None = None
    n_dim: int | None = None
    tensor: str | None = None

    def _get_domain_tag(self) -> str | None:
        """Return the domain tag of a state of the domain, vector, and tensor."""
        return _State(domain=self.domain, vector=self.vector, tensor=self.tensor)._get_domain_tag()


@dataclass(frozen=True)
class _State:
    """A state of an element, its domain, order, and lags."""

    domain: object = RR
    vector: bool = False
    order: float = 1
    lags: int = 0
    initial: Sequence[object] = ()
    period: float | None = None
    quantity: str | None = None
    history: object = None
    reference: str | None = None
    role: str | None = None
    tensor: str | None = None
    algebraic: bool = False
    group: MatrixGroup | None = None
    n_dim: int | None = None

    def _get_domain_tag(self) -> str | None:
        """Return the domain tag of the state.

        It returns `None` for a structure rewritten as a whole, such as a word.
        """
        if self.group is not None:
            return 'matrix group'
        if self.vector or self.tensor is not None:
            return 'vector'
        if isinstance(self.domain, PowerSeries):
            return 'power series'
        if self.domain is None or self.domain is object:
            return None
        return str(SystemTags._get_domain_kind(self.domain))


@dataclass(frozen=True)
class _RoleBinding:
    """A role of an interaction: what it binds and which values it reads."""

    variadic: bool = False
    noise: bool = False
    optional: bool = False
    elements: tuple[ElementKind, ...] = ()
    states: tuple[str, ...] = ()
    domains: tuple[str, ...] = ()


ROLE_ANNOTATIONS = {Role: Annotated[str, _RoleBinding()], WienerProcess: Annotated[tuple, _RoleBinding(noise=True)]}
DECLARATION_CLASSES = {'state': _State, 'constant': _Constant, 'role': _RoleBinding}


class BaseComponent[ContextT](_BaseEstimator[ContextT]):
    """An abstract component of a system, with a label, arguments, and tags.

    The components of a system are its elements, interactions, spaces, and the system itself, such as the ball of
    `Element('ball', values={'x': 10.0, 'm': 1.0})`. Every component has a label and stores its arguments under their
    own names, so `get_params`, `set_params`, and `clone` work on it. Its method `prepare(context)` checks the arguments
    and sets the attributes that end in `_`, such as `laws_` of an interaction. An element is prepared against the space
    of its system and an interaction against the elements its roles bind. Which values are states and which are
    constants follows from the laws. `get_tags` returns what a component can do, read from its arguments alone, so the
    tags are known before `prepare`. A component whose rules draw random numbers that its laws do not show sets the
    private class attribute `_draws`. It is the base of the populations and contacts of an epidemic and of the accounts
    and payments of an economy.

    Read more in the user guide, under Extend the library.

    Args:
        label:
            The name of the component, unique among the components of its system, such as `'ball'`.

    See Also:
        BaseConfig: The base of the engine classes, which run.
        BaseElement: The base of the components that hold values.

    Examples:
        >>> from skcomplex.components.base import BaseComponent
        >>> from skcomplex.systems import Element
        >>> ball = Element('ball', values={'x': 10.0, 'm': 1.0}).prepare()
        >>> isinstance(ball, BaseComponent), ball.label
        (True, 'ball')
    """

    _draws: ClassVar[bool] = False
    """Whether the run of the component draws random numbers that the kinds of its laws do not show."""

    _reparameterized: ClassVar[bool] = False
    """Whether every draw of the component is a uniform, normal, or relaxed draw that JAX differentiates."""

    _reports: ClassVar[tuple[str, ...]] = ()
    """The names of the values the rules of the component report at every frame of an agent-based run."""

    _declared_fields: tuple[Mapping[str, tuple[object, Declaration]], dict[str, Declaration]] | None = None
    """The declared variables last read and their full declarations, or `None` before the first read."""

    def __init__(self, label: str) -> None:
        self.label = label

    def _get_owner(self) -> str:
        """Return the class and the label of the component, which its errors name.

        An example is `LatticeSpace 'space'`.
        """
        return f'{type(self).__name__} {self.label!r}'

    def _check_label(self) -> None:
        """Raise an error for a label that is not a string.

        Raises:
            LabelError:
                The label is not a string.
        """
        if not isinstance(self.label, str):
            error_msg = f'The label of {type(self).__name__} must be a string, but it is {self.label!r}.'
            raise LabelError(error_msg)

    @staticmethod
    def _get_shape_of(value: object) -> tuple[bool, int | None, str | None]:
        """Return whether a value is a vector, its size, and its tensor symmetry.

        The size is the number of components of a vector or of rows of a matrix. A number is no vector, a list or an
        array of `n` numbers is a vector of `n` components, and a square matrix of 2 or 3 rows is a full tensor, which
        laws read as a Sage matrix. Any other array is a vector of one component per dimension of the space.
        """
        shape = np.shape(np.asarray(value, dtype=object))
        if not shape:
            return False, None, None
        if len(shape) == 1:
            return True, shape[0], None
        if len(shape) == MATRIX_AXES and shape[0] == shape[1] and shape[0] in TENSOR_DIMENSIONS:
            return False, shape[0], 'full'
        return True, None, None

    @staticmethod
    def _get_matrix_entries(value: object, tensor: str | None) -> object:
        """Return a matrix value as its entries, row after row.

        The matrices sit on the last two axes, so a group gives one matrix per member. Any other value is returned as it
        is.
        """
        if tensor is None:
            return value
        array = np.asarray(value)
        return array.reshape(*array.shape[:-2], array.shape[-2] * array.shape[-1])

    @staticmethod
    def _get_annotated(annotation: object) -> object:
        """Return the `Annotated` form an annotation stands for.

        A short annotation such as `State[float]` stands for the `Annotated` form it aliases, `Role` stands for a role
        of one element, `WienerProcess` for a role of Wiener processes, and any other annotation stands for itself. A
        short annotation inside `Annotated`, such as `Annotated[Role, 'boolean']`, stands for the form it aliases with
        the further metadata added. A role that may be `None`, such as `Role | None`, stands for an optional role.
        """
        others = [item for item in get_args(annotation) if item is not NoneType]
        if get_origin(annotation) in (UnionType, Union) and len(others) == 1 < len(get_args(annotation)):
            inner = BaseComponent._get_annotated(others[0])
            if get_origin(inner) is not Annotated:
                return annotation
            base, *metadata = get_args(inner)
            optional = [replace(item, optional=True) if isinstance(item, _RoleBinding) else item for item in metadata]
            return Annotated[base | None, *optional]
        if get_origin(annotation) is Annotated:
            inner, *extra = get_args(annotation)
            aliased = BaseComponent._get_annotated(inner)
            if aliased is not inner and get_origin(aliased) is Annotated:
                base, *metadata = get_args(aliased)
                return Annotated[base, *metadata, *extra]
            return annotation
        if annotation is Role or annotation is WienerProcess:
            return ROLE_ANNOTATIONS[annotation]
        alias = get_origin(annotation) or annotation
        return getattr(alias, '__value__', annotation) if isinstance(alias, TypeAliasType) else annotation

    @classmethod
    @functools.cache
    def _get_annotated_declarations(cls) -> dict[str, _Declaration]:
        """Return the declaration of every argument of the constructor annotated with one.

        The declarations come in the order of the constructor. The annotations of the constructors of the bases count
        too, and a subclass wins, so a subclass that takes an argument of its base again without annotating it keeps the
        declaration of the base. The declarations of a class are read once, since compiling a system reads them for
        every component. The words after a role, such as `Annotated[Role, 'boolean']`, are the domains the role accepts.

        Returns:
            declarations:
                A mapping from argument name to its declaration.
        """
        declarations: dict[str, _Declaration] = {}
        for klass in reversed(cls.__mro__):
            init = vars(klass).get('__init__')
            if init is None:
                continue
            for name, argument in inspect.signature(init, eval_str=True).parameters.items():
                metadata = getattr(cls._get_annotated(argument.annotation), '__metadata__', ())
                for item in metadata:
                    if isinstance(item, _State | _Constant | _RoleBinding):
                        declarations[name] = item
                    elif isinstance(item, PerMember):
                        item._check()
                        declarations[name] = _Constant(domain=cls._get_domain_in(metadata), shape=(item.role,))
                hinted = None if metadata else cls._get_role_of(argument.annotation)
                if hinted is not None:
                    declarations[name] = hinted
                domains = tuple(item for item in metadata if isinstance(item, str))
                role = declarations.get(name)
                if domains and isinstance(role, _RoleBinding) and role in metadata:
                    declarations[name] = replace(role, domains=(*role.domains, *domains))
        return {name: declarations[name] for name in inspect.signature(cls).parameters if name in declarations}

    @staticmethod
    def _get_domain_in(metadata: Sequence[object]) -> object:
        """Return the allowed values `Annotated` gives beside a marker.

        Without them, the values are the real numbers.
        """
        return next(
            (item for item in metadata if hasattr(item, '__contains__') and not isinstance(item, str)),
            RR,
        )

    @staticmethod
    def _get_role_of(annotation: object) -> _RoleBinding | None:
        """Return the role a type hint states, or `None` for a hint of no role.

        `Role` binds one element, `Role | None` one element or none, and a container of roles binds several, such as
        `tuple[Role, ...]` for the reactants of a reaction or a mapping keyed by roles for their amounts.
        """
        annotated = BaseComponent._get_annotated(annotation)
        if get_origin(annotated) is Annotated:
            return next((item for item in get_args(annotated)[1:] if isinstance(item, _RoleBinding)), None)
        origin, args = get_origin(annotated), get_args(annotated)
        if origin is Union or origin is UnionType:
            found = [role for arg in args if (role := BaseComponent._get_role_of(arg)) is not None]
            if not found:
                return None
            role = next((role for role in found if role.variadic), found[0])
            return replace(role, optional=NoneType in args)
        if origin in ROLE_CONTAINERS and any(BaseComponent._get_role_of(arg) is not None for arg in args):
            return _RoleBinding(variadic=True)
        return None

    @classmethod
    def _get_declared_laws(cls) -> tuple[type, ...] | None:
        """Return the law classes the class lists in `_law_classes`.

        The nearest class of the method resolution order that lists `_law_classes` decides, and the result is `None`
        when no class lists them.

        Returns:
            classes:
                The law classes, or `None` when the declarations do not show them.
        """
        for klass in cls.__mro__:
            if '_law_classes' in vars(klass):
                classes: tuple[type, ...] = vars(klass)['_law_classes']
                return classes
        return None

    @staticmethod
    def _is_equal(old: object, new: object) -> bool:
        """Return whether two values of a model constant are equal by value.

        Estimators are equal when they have the same class and equal params, sequences and mappings when their
        items are equal, and arrays when they have the same shape and entries, NaN equal to NaN. A value that cannot be
        compared is taken as changed.

        Args:
            old:
                The value the components were last built from.

            new:
                The current value.

        Returns:
            equal:
                Whether the values are equal.
        """
        if old is new:
            return True
        if type(old) is not type(new):
            return False
        if isinstance(old, BaseEstimator) and isinstance(new, BaseEstimator):
            old, new = old.get_params(deep=False), new.get_params(deep=False)
        if isinstance(old, Mapping) and isinstance(new, Mapping):
            equal = old.keys() == new.keys() and all(BaseComponent._is_equal(old[key], new[key]) for key in old)
        elif isinstance(old, list | tuple) and isinstance(new, list | tuple):
            equal = len(old) == len(new) and all(BaseComponent._is_equal(*pair) for pair in zip(old, new, strict=True))
        elif isinstance(old, np.ndarray) and isinstance(new, np.ndarray):
            equal = old.shape == new.shape and BaseComponent._is_equal_array(old, new)
        elif isinstance(old, float | np.floating) and isinstance(new, float | np.floating) and np.isnan(old):
            equal = bool(np.isnan(new))
        else:
            try:
                equal = bool(old == new)
            except (TypeError, ValueError):
                equal = False
        return equal

    @staticmethod
    def _is_equal_array(old: np.ndarray, new: np.ndarray) -> bool:
        """Return whether two arrays of the same shape hold equal entries.

        NaN counts as equal to NaN.
        """
        if np.dtype(object) in (old.dtype, new.dtype):
            return all(BaseComponent._is_equal(*pair) for pair in zip(old.ravel(), new.ravel(), strict=True))
        try:
            return bool(np.array_equal(old, new, equal_nan=True))
        except TypeError:
            return bool(np.array_equal(old, new))

    def _get_tags(self) -> Tags:
        """Return the tags the declarations show, with unknown laws by default."""
        return Tags(system_tags=SystemTags(laws=None, law_forms=None, randomness=None))

    def _get_draws(self) -> bool:
        """Return whether the component draws random numbers its law kinds do not show.

        The default is `_draws`.
        """
        return self._draws

    def get_tags(self) -> Tags:
        """Return the tags of the component: what it is and holds.

        They come from its declarations and its arguments alone, and a component that draws is stochastic.

        Returns:
            tags:
                The tags of the component, known before it is prepared, whose `system_tags` hold what it holds.

        Examples:
            A component whose rules draw random numbers declares it, so its randomness is stochastic:

            >>> from skcomplex.systems import Element
            >>> class WalkerElement(Element):
            ...     _draws = True
            >>> WalkerElement('walker').get_tags().system_tags.randomness
            'stochastic'
        """
        tags = self._get_tags()
        held = tags.system_tags
        if held is None:
            return tags
        held = replace(held, randomness='stochastic') if self._get_draws() else held
        held = replace(held, reparameterized=True) if self._reparameterized else held
        return replace(tags, system_tags=held)

    _shared_arguments: ClassVar[tuple[str, ...]] = ()
    """The arguments of a run that every system takes, which hold no value a law reads."""

    def _prepare_in(self, context: ContextT | None = None) -> Self:
        """Check the component and prepare it on what the engine gives it.

        The engine prepares a component on the space of its system or on the namespace of a binding through this
        method, since `prepare` of a component that is a system compiles it.

        Args:
            context:
                The space of the system, the namespace of a binding, or `None`.

        Returns:
            self:
                The prepared component.
        """
        self._check()
        self._prepare(cast('ContextT', context))
        self._prepared = True
        return self

    def _get_compiled(self) -> BaseComponent:
        """Return the component the engine compiles, the component itself by default.

        A component whose space is a space of cells returns a copy that states the cells in the arguments the engine
        reads.
        """
        return self

    def _get_compiled_components(self) -> list[BaseComponent]:
        """Return the components the engine compiles in place of this one, by default one.

        An element that holds laws adds the interaction that runs them.
        """
        return [self._get_compiled()]

    def _get_law_params(self) -> dict[str, object]:
        """Return the arguments the laws may read as constants, by name.

        This is the one route through which the library reads the constants of a component. They are the arguments of
        the constructor, in their order, then the arguments of the constructors of its bases that a subclass passes on
        through keywords, as `get_params` reads the constructor of the class alone.
        """
        params = self.get_params(deep=False)
        names, base_names = type(self)._get_law_param_names()
        found = {name: params.get(name) for name in names}
        stored = vars(self)
        for name in base_names:
            if found.get(name) is None and name in stored:
                found[name] = stored[name]
        return found

    def _get_law_param(self, name: str) -> object:
        """Return the argument of a name that `_get_law_params` gives, reading it alone.

        Agent rules read an argument for every agent in every step, so it reads the one argument and not all of them.

        Args:
            name:
                The name of the argument.

        Returns:
            value:
                The value of the argument.

        Raises:
            KeyError:
                `_get_law_params` gives no argument of that name.
        """
        names, base_names = type(self)._get_law_param_names()
        value = getattr(self, name) if name in names else None
        if value is None and name in base_names:
            stored = vars(self)
            if name in stored:
                return stored[name]
        if value is None and name not in names:
            raise KeyError(name)
        return value

    def _get_compiled_params(self) -> dict[str, object]:
        """Return the constants the laws read that the compiler may declare, by name.

        They are those of `_get_law_params` without the arguments of the bases that the constructor of the class does
        not take, such as the carrying capacity of a growth whose exponential subclass fixes the form and takes the rate
        alone. A law still reads such an argument as a number.
        """
        names, base_names = type(self)._get_law_param_names()
        passed_on = set(base_names) - set(names)
        return {name: value for name, value in self._get_law_params().items() if name not in passed_on}

    @classmethod
    @functools.cache
    def _get_law_param_names(cls) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the names `_get_law_params` reads, once per class.

        They are the arguments of the constructor of the class, in their order, and the keyword arguments of the
        constructors of its bases, in the order of the bases.
        """
        shared = cls._shared_arguments
        names = tuple(name for name in inspect.signature(cls).parameters if name not in shared)
        base_names: list[str] = []
        for klass in cls.__mro__[1:]:
            constructor = vars(klass).get('__init__')
            if constructor is None or klass is object:
                continue
            base_names.extend(
                name
                for name, argument in inspect.signature(constructor).parameters.items()
                if argument.kind in KEYWORD_KINDS and name not in shared
            )
        return names, tuple(base_names)

    def _get_declared(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the variables the component declares from data, none by default.

        Each name maps to its value and its declaration, a dict of its kind, `'state'`, `'constant'`, or `'role'`, and
        the fields it sets, such as `(100.0, {'kind': 'state', 'order': 2})`.
        """
        return {}

    def _get_data_declarations(self) -> dict[str, _Declaration]:
        """Return the declaration of every variable declared from data."""
        return {name: self._get_declaration_of(fields) for name, (_, fields) in self._get_declared().items()}

    def _get_own_declarations(self) -> dict[str, _Declaration]:
        """Return the declarations of this component.

        They are those of its class, then those it declares from data.
        """
        return {**self._get_annotated_declarations(), **self._get_data_declarations()}

    @staticmethod
    def _get_declaration_of(fields: Declaration) -> _Declaration:
        """Return the declaration a dict of its kind and fields gives."""
        kind = fields.get('kind')
        if kind not in DECLARATION_CLASSES:
            error_msg = f'A declaration has the kind {kind!r}. Use one of {", ".join(DECLARATION_CLASSES)}.'
            raise ValidationError(error_msg)
        declaration_class = DECLARATION_CLASSES[str(kind)]
        given = {name: value for name, value in fields.items() if name not in HIDDEN_FIELDS}
        unknown = sorted(set(given) - {item.name for item in dataclass_fields(declaration_class)})
        if unknown:
            error_msg = f'A declaration of the kind {kind!r} has the unknown field {unknown[0]!r}.'
            raise ValidationError(error_msg)
        return declaration_class(**given)

    @staticmethod
    def _get_fields_of(declaration: _Declaration) -> Declaration:
        """Return a declaration as a dict of its kind and fields.

        A state and a constant also give their domain tag.
        """
        kind = next(
            name
            for name, declaration_class in DECLARATION_CLASSES.items()
            if isinstance(declaration, declaration_class)
        )
        fields = cast(Declaration, {'kind': kind, **vars(declaration)})
        if not isinstance(declaration, _RoleBinding):
            fields['domain_tag'] = declaration._get_domain_tag()
        return fields

    @classmethod
    @functools.cache
    def _get_class_declarations(cls) -> dict[str, Declaration]:
        """Return the declaration of every variable the constructor of the class declares."""
        return {
            name: cls._get_fields_of(declaration) for name, declaration in cls._get_annotated_declarations().items()
        }

    def get_declarations(self) -> dict[str, Declaration]:
        """Return the declaration of every variable the component declares.

        The variables are the arguments of the constructor annotated as states, constants, or roles, then those the
        component declares from data: an element the values it takes as data, and an interaction its numeric arguments
        as constants and its `roles` as roles. Their values are those `get_params` gives.

        A declaration is a dict of its kind, `'state'`, `'constant'`, or `'role'`, and its fields. A state gives its
        `domain`, `vector`, `order`, `lags`, `initial`, `period`, `quantity`, `history`, `reference`, `role`,
        `tensor`, `algebraic`, `group`, and `n_dim`, a constant its `domain`, `vector`, `per`, `adaptive`, `bounds`,
        `shape`, `n_dim`, and `tensor`, and a role its `variadic`, `noise`, `optional`, `elements`, `states`, and
        `domains`. A state and a constant also give their `domain_tag`, such as `'real'`. It lists the target of a
        force, the prey of a predator, and the reactants of a reaction.

        Read more in the user guide, under Extend the library.

        Returns:
            declarations:
                The declaration of every such variable, by name, in the order of the constructor and then of the data.

        See Also:
            get_params: Returns the values of the arguments.

        Examples:
            >>> from skcomplex.systems import Interaction
            >>> from skcomplex.types import Role
            >>> class PullInteraction(Interaction):
            ...     def __init__(self, label: str, target: Role = 'ball') -> None:
            ...         super().__init__(label)
            ...         self.target = target
            >>> declaration = PullInteraction('pull').get_declarations()['target']
            >>> declaration['kind'], declaration['variadic']
            ('role', False)
        """
        given = self._get_declared()
        known = self._declared_fields
        if known is None or known[0] is not given:
            fields = {name: self._get_fields_of(self._get_declaration_of(item)) for name, (_, item) in given.items()}
            known = (given, fields)
            self._declared_fields = known
        declarations = {**self._get_class_declarations(), **known[1]}
        return {name: fields.copy() for name, fields in declarations.items()}

    def _check(self) -> None:
        """Raise an error for a label or a declaration that is invalid.

        A child starts its own `_check` with `super()._check()`, so these checks come first, and then checks its own
        arguments, naming itself and the constant.

        Raises:
            ValidationError:
                The label or a declaration is invalid, named in the message.
        """
        self._check_declarations()

    def _prepare(self, context: ContextT) -> None:
        """Prepare nothing, since `_check` has checked the arguments.

        A child starts its own `_prepare` with `super()._prepare(context)` and sets its attributes that end in `_`.

        Args:
            context:
                The context of the component, which this base does not read.
        """

    def _check_declarations(self) -> None:
        """Raise an error for a label or a declaration that is invalid.

        Raises:
            ValidationError:
                The label is invalid, a variable declared from data is no state, constant, or role, or the declaration
                of a state, a constant, or a role is invalid.
        """
        self._check_label()
        declared = {}
        for name, (_, fields) in self._get_declared().items():
            try:
                declared[name] = self._get_declaration_of(fields)
            except ValidationError as error:
                error_msg = f'The declared variable {name} of {self._get_owner()} is invalid. {error}'
                raise ValidationError(error_msg) from error
        declarations = {**self._get_annotated_declarations(), **declared}
        for name, declaration in declarations.items():
            try:
                self._check_declared(declaration)
            except ValidationError as error:
                error_msg = f'The argument {name} of {self._get_owner()} is invalid. {error}'
                raise type(error)(error_msg) from error

    @staticmethod
    def _check_declared(declaration: _Declaration) -> None:
        """Raise an error for an invalid declaration of a state, a constant, or a role.

        A role is invalid when it is both variadic and a noise role.
        """
        if isinstance(declaration, _State):
            BaseComponent._check_declared_state(declaration)
        elif isinstance(declaration, _Constant):
            BaseComponent._check_declared_constant(declaration)
        elif declaration.variadic and declaration.noise:
            error_msg = 'A role takes either variadic=True or noise=True, not both.'
            raise ValidationError(error_msg)

    @staticmethod
    def _check_declared_group(declaration: _State) -> None:
        """Raise an error for a matrix group state that is not a plain state.

        A matrix group state cannot also be a vector, a tensor, or of another order or with lags.
        """
        if declaration.group is not None and (
            declaration.vector or declaration.tensor is not None or declaration.order != 1 or declaration.lags
        ):
            error_msg = (
                f'A state of the group {declaration.group.name}({declaration.group.degree}) holds its matrices alone. '
                'Remove `vector`, `tensor`, `order`, and `lags`.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _check_declared_state(declaration: _State) -> None:
        """Raise an error for a state with bad order, lags, initial values, or reference.

        The reference of a state must be scalar.

        Args:
            declaration:
                The state to check.

        Raises:
            ValidationError:
                The order or the lags are invalid, there are more initial values than derivatives or lags, or a state
                naming a member of a group is not a scalar of order 1 without lags, or the tensor symmetry is unknown or
                given together with a vector, or an algebraic state has an order other than 1 or lags, or a matrix
                group state is also a vector, a tensor, or a state of another order or with lags.
        """
        BaseComponent._check_declared_group(declaration)
        if declaration.algebraic and (declaration.order != 1 or declaration.lags):
            error_msg = (
                f'An algebraic state has order 1 and no lags, but got the order {declaration.order!r} and '
                f'{declaration.lags!r} lags. Its equations determine its value, so remove `order` and `lags`.'
            )
            raise ValidationError(error_msg)
        if declaration.tensor is not None and declaration.vector:
            error_msg = f'A state takes either vector=True or tensor={declaration.tensor!r}, not both.'
            raise ValidationError(error_msg)
        if declaration.tensor is not None and declaration.tensor not in SymmetryKind:
            error_msg = f'The tensor symmetry is {declaration.tensor!r}. Use one of {", ".join(SymmetryKind)}.'
            raise ValidationError(error_msg)
        if declaration.role not in STATE_ROLES:
            error_msg = (
                f'The role of a state is one of {", ".join(map(repr, STATE_ROLES))}, but got {declaration.role!r}.'
            )
            raise ValidationError(error_msg)
        if declaration.reference is not None and (
            declaration.vector or declaration.tensor or declaration.group or declaration.order != 1 or declaration.lags
        ):
            error_msg = (
                f'The state naming a member of {declaration.reference!r} is not a scalar of order 1 without lags.'
            )
            raise ValidationError(error_msg)
        integral = float(declaration.order).is_integer()
        if not (math.isfinite(declaration.order) and declaration.order > 0 and (integral or declaration.order < 1)):
            error_msg = (
                f'The order {declaration.order!r} is neither an integer of at least 1 nor a real number in (0, 1).'
            )
            raise ValidationError(error_msg)
        if not (isinstance(declaration.lags, int) and declaration.lags >= 0):
            error_msg = f'The lags {declaration.lags!r} are not a nonnegative integer.'
            raise ValidationError(error_msg)
        if declaration.order != 1 and declaration.lags:
            error_msg = 'A state takes either an order other than 1 or lags, not both.'
            raise ValidationError(error_msg)
        companions = max(int(declaration.order) - 1 if integral else 0, declaration.lags)
        if len(declaration.initial) > companions:
            error_msg = f'{len(declaration.initial)} initial values were given for {companions} derivatives or lags.'
            raise ValidationError(error_msg)

    @staticmethod
    def _check_declared_constant(declaration: _Constant) -> None:
        """Raise an error for an invalid constant per role, bad bounds, or a bad shape.

        A constant per role must not be a vector or adaptive.

        Args:
            declaration:
                The constant to check.

        Raises:
            ValidationError:
                The constant is per entry of a role and a vector or adaptive, has bounds without being adaptive or
                with a lower bound above the upper one, or has a shape that is empty, not role names, or combined with
                `vector` or `per`.
        """
        if declaration.per is not None and (declaration.vector or declaration.adaptive):
            error_msg = f'A constant per entry of the role {declaration.per!r} is neither a vector nor adaptive.'
            raise ValidationError(error_msg)
        if declaration.bounds is not None and not (
            declaration.adaptive and float(declaration.bounds[0]) <= float(declaration.bounds[1])
        ):
            error_msg = (
                f'The bounds {declaration.bounds!r} need an adaptive constant and a lower bound at most the upper one.'
            )
            raise ValidationError(error_msg)
        if declaration.shape is not None and (
            not declaration.shape
            or not all(isinstance(role, str) for role in declaration.shape)
            or declaration.vector
            or declaration.per
        ):
            error_msg = (
                f'The shape {declaration.shape!r} of a constant is a nonempty tuple of role names, and a shaped '
                'constant is neither a vector nor per entry of a role.'
            )
            raise ValidationError(error_msg)

    def _prepare_on(self, space: ContextT | None) -> None:
        """Prepare the component on the space of its system, checking its arguments."""
        self._prepare_in(space)
