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
from typing import Annotated, ClassVar, TypeAliasType, Union, cast, get_args, get_origin

import numpy as np
from sage.all__sagemath_symbolics import RR
from sklearn.base import BaseEstimator

from .._tags import SystemTags, Tags, get_domain_kind
from ..base import _BaseEstimator
from ..enums import ElementKind, SymmetryKind
from ..errors import LabelError, ValidationError
from ..types import TENSOR_DIMENSIONS, Declaration, MatrixGroup, PowerSeries, Role, WienerProcess

MATRIX_AXES = 2
ROLE_CONTAINERS = (tuple, list, Sequence, Mapping, dict)
STATE_ROLES = ('position', 'site', 'direction', 'phase', 'velocity', None)
HIDDEN_FIELDS = ('kind', 'domain_tag')

type _Declaration = _State | _Parameter | _RoleBinding


@dataclass(frozen=True)
class _Parameter:
    """A parameter of an element or an interaction."""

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
        return str(get_domain_kind(self.domain))


@dataclass(frozen=True)
class _RoleBinding:
    """A role of an interaction: what it binds and which values it reads."""

    variadic: bool = False
    noise: bool = False
    optional: bool = False
    elements: tuple[ElementKind, ...] = ()
    states: tuple[str, ...] = ()
    domains: tuple[str, ...] = ()

    def _check(self) -> None:
        """Raise an error for a role that is both variadic and a noise role.

        Raises:
            ValidationError:
                The role is both variadic and a noise role.
        """
        if self.variadic and self.noise:
            error_msg = 'A role takes either variadic=True or noise=True, not both.'
            raise ValidationError(error_msg)


ROLE_ANNOTATIONS = {Role: Annotated[str, _RoleBinding()], WienerProcess: Annotated[tuple, _RoleBinding(noise=True)]}
DECLARATION_CLASSES = {'state': _State, 'parameter': _Parameter, 'role': _RoleBinding}


class BaseComponent[ContextT](_BaseEstimator[ContextT]):
    """An abstract component of a system, with a label, arguments, and tags.

    The components of a system are its elements, interactions, spaces, and the system itself, such as the ball of
    `Element('ball', values={'x': 10.0, 'm': 1.0})`. Every component has a label and stores its arguments under their
    own names, so `get_params`, `set_params`, and `clone` work on it. Its method `prepare(context)` checks the arguments
    and sets the attributes that end in `_`, such as `laws_` of an interaction. An element is prepared against the space
    of its system and an interaction against the elements its roles bind. Which values are states and which are
    parameters follows from the laws. `get_tags` returns what a component can do, read from its arguments alone, so the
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
        >>> from skcomplex.core.components.base import BaseComponent
        >>> from skcomplex.core.components.elements import Element
        >>> ball = Element('ball', values={'x': 10.0, 'm': 1.0}).prepare()
        >>> isinstance(ball, BaseComponent), ball.label
        (True, 'ball')
    """

    _draws: ClassVar[bool] = False
    """Whether the run of the component draws random numbers that the kinds of its laws do not show."""

    _reparameterized: ClassVar[bool] = False
    """Whether every draw of the component is a uniform, normal, or relaxed draw that JAX differentiates."""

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
    def _get_specs(cls) -> dict[str, _Declaration]:
        """Return the spec of every argument of the constructor annotated with one.

        The specs come in the order of the constructor. The annotations of the constructors of the bases count too, and
        a subclass wins, so a subclass that takes an argument of its base again without annotating it keeps the spec of
        the base. The specs of a class are read once, since compiling a system reads them for every component. The
        words after a role, such as `Annotated[Role, 'boolean']`, are the domains the role accepts.

        Returns:
            specs:
                A mapping from argument name to its spec.
        """
        specs: dict[str, _Declaration] = {}
        for klass in reversed(cls.__mro__):
            init = vars(klass).get('__init__')
            if init is None:
                continue
            for name, argument in inspect.signature(init, eval_str=True).parameters.items():
                metadata = getattr(cls._get_annotated(argument.annotation), '__metadata__', ())
                for item in metadata:
                    if isinstance(item, _State | _Parameter | _RoleBinding):
                        specs[name] = item
                hinted = None if metadata else cls._get_role_of(argument.annotation)
                if hinted is not None:
                    specs[name] = hinted
                domains = tuple(item for item in metadata if isinstance(item, str))
                role = specs.get(name)
                if domains and isinstance(role, _RoleBinding) and role in metadata:
                    specs[name] = replace(role, domains=(*role.domains, *domains))
        return {name: specs[name] for name in inspect.signature(cls).parameters if name in specs}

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
        """Return whether two values of a model parameter are equal by value.

        Estimators are equal when they have the same class and equal parameters, sequences and mappings when their
        items are equal, and arrays when they have the same shape and entries. A value that cannot be compared is
        taken as changed.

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
            equal = old.shape == new.shape and bool(np.array_equal(old, new))
        else:
            try:
                equal = bool(old == new)
            except (TypeError, ValueError):
                equal = False
        return equal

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

            >>> from skcomplex.core.components.elements import Element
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

    def _get_declared(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the variables the component declares from data, none by default.

        Each name maps to its value and its declaration, a dict of its kind, `'state'`, `'parameter'`, or `'role'`,
        and the fields it sets, such as `(100.0, {'kind': 'state', 'order': 2})`.
        """
        return {}

    def _get_declared_specs(self) -> dict[str, _Declaration]:
        """Return the declaration of every variable declared from data."""
        return {name: self._get_spec_of(fields) for name, (_, fields) in self._get_declared().items()}

    def _get_component_specs(self) -> dict[str, _Declaration]:
        """Return the specs of this component.

        They are those of its class, then those it declares from data.
        """
        return {**self._get_specs(), **self._get_declared_specs()}

    @staticmethod
    def _get_spec_of(fields: Declaration) -> _Declaration:
        """Return the declaration a dict of its kind and fields gives."""
        kind = fields.get('kind')
        if kind not in DECLARATION_CLASSES:
            error_msg = f'A declaration has the kind {kind!r}. Use one of {", ".join(DECLARATION_CLASSES)}.'
            raise ValidationError(error_msg)
        spec_class = DECLARATION_CLASSES[str(kind)]
        given = {name: value for name, value in fields.items() if name not in HIDDEN_FIELDS}
        unknown = sorted(set(given) - {item.name for item in dataclass_fields(spec_class)})
        if unknown:
            error_msg = f'A declaration of the kind {kind!r} has the unknown field {unknown[0]!r}.'
            raise ValidationError(error_msg)
        return spec_class(**given)

    @staticmethod
    def _get_fields_of(spec: _Declaration) -> Declaration:
        """Return a declaration as a dict of its kind and fields.

        A state and a parameter also give their domain tag.
        """
        kind = next(name for name, spec_class in DECLARATION_CLASSES.items() if isinstance(spec, spec_class))
        fields = cast(Declaration, {'kind': kind, **vars(spec)})
        if not isinstance(spec, _RoleBinding):
            fields['domain_tag'] = spec._get_domain_tag()
        return fields

    @classmethod
    def get_declarations(cls) -> dict[str, Declaration]:
        """Return the declaration of every variable the class declares.

        The variables are the arguments of the constructor annotated as states, parameters, or roles.

        A declaration is a dict of its kind, `'state'`, `'parameter'`, or `'role'`, and its fields. A state gives its
        `domain`, `vector`, `order`, `lags`, `initial`, `period`, `quantity`, `history`, `reference`, `role`,
        `tensor`, `algebraic`, `group`, and `n_dim`, a parameter its `domain`, `vector`, `per`, `adaptive`, `bounds`,
        `shape`, `n_dim`, and `tensor`, and a role its `variadic`, `noise`, `optional`, `elements`, `states`, and
        `domains`. A state and a parameter also give their `domain_tag`, such as `'real'`. It lists the target of a
        force, the prey of a predator, and the reactants of a reaction.

        Read more in the user guide, under Extend the library.

        Returns:
            declarations:
                The declaration of every such argument, by name, in the order of the constructor.

        See Also:
            get_declared: Returns the variables an instance declares from data.

        Examples:
            >>> from skcomplex.core.components.interactions import Interaction
            >>> from skcomplex.core.types import Role
            >>> class PullInteraction(Interaction):
            ...     def __init__(self, label: str, target: Role = 'ball') -> None:
            ...         super().__init__(label)
            ...         self.target = target
            >>> declaration = PullInteraction.get_declarations()['target']
            >>> declaration['kind'], declaration['variadic']
            ('role', False)
        """
        return {name: cls._get_fields_of(spec) for name, spec in cls._get_specs().items()}

    def get_declared(self) -> dict[str, tuple[object, Declaration]]:
        """Return the variables declared from data, with their values and declarations.

        A declaration is a dict of its kind and its fields, as `get_declarations` gives it. An element declares the
        values it takes as data, and an interaction its numeric arguments as parameters and its `roles` as roles.
        The result is read once for the same declarations, since compiling a system reads it often.

        Read more in the user guide, under Extend the library.

        Returns:
            declared:
                The value and the declaration of every variable declared from data, by name.

        See Also:
            get_declarations: Returns the variables the class declares.

        Examples:
            >>> from skcomplex.core.components.interactions import Interaction
            >>> value, declaration = Interaction('pull', roles={'target': 'ball'}).get_declared()['target']
            >>> value, declaration['kind']
            ('ball', 'role')
        """
        given = self._get_declared()
        known = getattr(self, '_declared_fields', None)
        if known is not None and known[0] is given:
            return known[1]
        declared = {
            name: (value, self._get_fields_of(self._get_spec_of(fields))) for name, (value, fields) in given.items()
        }
        self._declared_fields = (given, declared)
        return declared

    def _check(self) -> None:
        """Raise an error for a label or a declared spec that is invalid.

        A child starts its own `_check` with `super()._check()`, so these checks come first, and then checks its own
        arguments, naming itself and the parameter.

        Raises:
            ValidationError:
                The label or a declared spec is invalid, named in the message.
        """
        self._check_specs()

    def _prepare(self, context: ContextT) -> None:
        """Prepare nothing, since `_check` has checked the arguments.

        A child starts its own `_prepare` with `super()._prepare(context)` and sets its attributes that end in `_`.

        Args:
            context:
                The context of the component, which this base does not read.
        """

    def _check_specs(self) -> None:
        """Raise an error for a label or a declared spec that is invalid.

        Raises:
            ValidationError:
                The label is invalid, a variable declared from data is no state, parameter, or role, or the spec of a
                state, a parameter, or a role is invalid.
        """
        self._check_label()
        declared = {}
        for name, (_, fields) in self._get_declared().items():
            try:
                declared[name] = self._get_spec_of(fields)
            except ValidationError as error:
                error_msg = f'The declared variable {name} of {self._get_owner()} is invalid. {error}'
                raise ValidationError(error_msg) from error
        specs = {**self._get_specs(), **declared}
        for name, spec in specs.items():
            try:
                self._check_declared(spec)
            except ValidationError as error:
                error_msg = f'The argument {name} of {self._get_owner()} is invalid. {error}'
                raise type(error)(error_msg) from error

    @staticmethod
    def _check_declared(spec: _Declaration) -> None:
        """Raise an error for the spec of a state, a parameter, or a role that is invalid."""
        if isinstance(spec, _State):
            BaseComponent._check_declared_state(spec)
        elif isinstance(spec, _Parameter):
            BaseComponent._check_declared_parameter(spec)
        else:
            spec._check()

    @staticmethod
    def _check_declared_group(spec: _State) -> None:
        """Raise an error for a matrix group state that is not a plain state.

        A matrix group state cannot also be a vector, a tensor, or of another order or with lags.
        """
        if spec.group is not None and (spec.vector or spec.tensor is not None or spec.order != 1 or spec.lags):
            error_msg = (
                f'A state of the group {spec.group.name}({spec.group.degree}) holds its matrices alone. Remove '
                '`vector`, `tensor`, `order`, and `lags`.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _check_declared_state(spec: _State) -> None:
        """Raise an error for a state with bad order, lags, initial values, or reference.

        The reference of a state must be scalar.

        Args:
            spec:
                The state to check.

        Raises:
            ValidationError:
                The order or the lags are invalid, there are more initial values than derivatives or lags, or a state
                naming a member of a group is not a scalar of order 1 without lags, or the tensor symmetry is unknown or
                given together with a vector, or an algebraic state has an order other than 1 or lags, or a matrix
                group state is also a vector, a tensor, or a state of another order or with lags.
        """
        BaseComponent._check_declared_group(spec)
        if spec.algebraic and (spec.order != 1 or spec.lags):
            error_msg = (
                f'An algebraic state has order 1 and no lags, but got the order {spec.order!r} and {spec.lags!r} lags. '
                'Its equations determine its value, so remove `order` and `lags`.'
            )
            raise ValidationError(error_msg)
        if spec.tensor is not None and spec.vector:
            error_msg = f'A state takes either vector=True or tensor={spec.tensor!r}, not both.'
            raise ValidationError(error_msg)
        if spec.tensor is not None and spec.tensor not in SymmetryKind:
            error_msg = f'The tensor symmetry is {spec.tensor!r}. Use one of {", ".join(SymmetryKind)}.'
            raise ValidationError(error_msg)
        if spec.role not in STATE_ROLES:
            error_msg = f'The role of a state is one of {", ".join(map(repr, STATE_ROLES))}, but got {spec.role!r}.'
            raise ValidationError(error_msg)
        if spec.reference is not None and (spec.vector or spec.tensor or spec.group or spec.order != 1 or spec.lags):
            error_msg = f'The state naming a member of {spec.reference!r} is not a scalar of order 1 without lags.'
            raise ValidationError(error_msg)
        integral = float(spec.order).is_integer()
        if not (math.isfinite(spec.order) and spec.order > 0 and (integral or spec.order < 1)):
            error_msg = f'The order {spec.order!r} is neither an integer of at least 1 nor a real number in (0, 1).'
            raise ValidationError(error_msg)
        if not (isinstance(spec.lags, int) and spec.lags >= 0):
            error_msg = f'The lags {spec.lags!r} are not a nonnegative integer.'
            raise ValidationError(error_msg)
        if spec.order != 1 and spec.lags:
            error_msg = 'A state takes either an order other than 1 or lags, not both.'
            raise ValidationError(error_msg)
        companions = max(int(spec.order) - 1 if integral else 0, spec.lags)
        if len(spec.initial) > companions:
            error_msg = f'{len(spec.initial)} initial values were given for {companions} derivatives or lags.'
            raise ValidationError(error_msg)

    @staticmethod
    def _check_declared_parameter(spec: _Parameter) -> None:
        """Raise an error for an invalid parameter per role, bad bounds, or a bad shape.

        A parameter per role must not be a vector or adaptive.

        Args:
            spec:
                The parameter to check.

        Raises:
            ValidationError:
                The parameter is per entry of a role and a vector or adaptive, has bounds without being adaptive or
                with a lower bound above the upper one, or has a shape that is empty, not role names, or combined with
                `vector` or `per`.
        """
        if spec.per is not None and (spec.vector or spec.adaptive):
            error_msg = f'A parameter per entry of the role {spec.per!r} is neither a vector nor adaptive.'
            raise ValidationError(error_msg)
        if spec.bounds is not None and not (spec.adaptive and float(spec.bounds[0]) <= float(spec.bounds[1])):
            error_msg = (
                f'The bounds {spec.bounds!r} need an adaptive parameter and a lower bound at most the upper one.'
            )
            raise ValidationError(error_msg)
        if spec.shape is not None and (
            not spec.shape or not all(isinstance(role, str) for role in spec.shape) or spec.vector or spec.per
        ):
            error_msg = (
                f'The shape {spec.shape!r} of a parameter is a nonempty tuple of role names, and a shaped parameter is '
                'neither a vector nor per entry of a role.'
            )
            raise ValidationError(error_msg)

    def _prepare_on(self, space: ContextT | None) -> None:
        """Prepare the component on the space of its system, checking its arguments."""
        self.prepare(space)
