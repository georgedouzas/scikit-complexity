"""Define the abstract base of every interaction."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import copy
import inspect
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass, replace
from operator import lt as operator_lt
from types import SimpleNamespace, UnionType
from typing import ClassVar, Self, Union, cast, get_args, get_origin

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC, RR, SR, ZZ, Expression, I, function, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.structure.element import Matrix
from sage.symbolic.function import SymbolicFunction
from sage.symbolic.operators import FDerivativeOperator

from ...errors import ParameterShapeError, RoleError, SpaceError, ValidationError
from .._declared_variable import _DeclaredVariable
from .._parameter import _Parameter
from .._role_binding import RoleBinding
from .._state import _State
from .._tags import Tags
from ..base import BaseComponent
from ..laws import BaseLaw, NoiseLaw, ObjectiveLaw, RateLaw, RequirementsResult, UpdateLaw
from ..laws._flow_term import FlowTermLaw
from ..laws._ordered_noise import _OrderedNoiseLaw
from ..laws._ordered_rate import _OrderedRateLaw
from ..laws._rule import _RuleLaw
from ..laws.utils import relax
from ..laws.utils._fractional import fractional_of
from ..laws.utils._history import delayed, derivative, lag
from ..laws.utils._relaxations import relaxation_of
from ..spaces import BaseNeighborhood, BaseSpace, ContinuousSpace
from ..types import AgentViewProtocol, SystemViewProtocol

GRID_CANDIDATES = ('neighbors', 'cell', 'local')
WIENER_SIZE = 3


class _RealFunction(SymbolicFunction):
    """A real function of time, such as `x(t)` for a real state `x`."""

    def __init__(self, name: str) -> None:
        super().__init__(name, nargs=1)

    def _conjugate_(self, *args: Expression) -> Expression:
        """Return the function itself, as it is real."""
        return self(*args)


class BaseInteraction(BaseComponent[SimpleNamespace]):
    """An abstract interaction, the component that changes the values of elements.

    An interaction binds elements through roles, such as `'source'` and `'target'`, reads their values, and returns the
    laws that change them in `laws_` when it is prepared. It holds no values of its own, and a value on a link, such as
    the weight of an edge, lives in an element on the edges of a network. A subclass takes each role, typed `Role`, and
    each parameter as a plain argument of its `__init__` and stores it under the same name, as a scikit-learn estimator
    does, and lists the laws it may return in `law_classes`, so that `get_requirements` and `get_tags` name them before
    a run. Its subclasses spread an infection in an epidemic, run a chemical reaction, and pay wages from a firm to its
    workers.

    Read more in the user guide, under Interactions.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'growth'`.

    Attributes:
        laws_:
            The laws the interaction states for the elements it was last prepared against.

    See Also:
        Interaction: Runs its laws once for the elements its roles bind.
        BaseElement: The base of the components that hold values.

    Examples:
        >>> from skcomplex.core.components.interactions import BaseInteraction, Interaction
        >>> growth = Interaction('growth', roles={'target': 'rabbits'})
        >>> isinstance(growth, BaseInteraction), growth.label
        (True, 'growth')
    """

    law_classes: ClassVar[tuple[type[BaseLaw], ...]] = ()
    laws_: Sequence[BaseLaw]

    def _get_argument(self, name: str) -> object:
        """Return the value of an argument of the general interaction.

        It reads the argument under its subclass name, and returns `None` without one.

        Args:
            name:
                The name of the argument in the general interaction, such as `'noise'`.

        Returns:
            value:
                The value of the argument, or `None` when the interaction has no such attribute.
        """
        return getattr(self, self._get_parameter(name), None)

    def _get_variant_tags(
        self,
        classes: Sequence[type[BaseLaw]],
        *,
        stochastic: bool = False,
        structure: frozenset[str] = frozenset(),
    ) -> Tags:
        """Return the tags of the laws an interaction returns for its arguments.

        The tags are unknown when the class lists no law classes.

        Args:
            classes:
                The law classes the arguments choose.

            stochastic:
                Whether the arguments make laws of deterministic kinds draw, such as an update with a probability.

            structure:
                How the laws change the structure of the system, such as `'changing topology'`.

        Returns:
            tags:
                The tags of the chosen laws, or unknown law kinds when a subclass writes laws it does not list.
        """
        if self._get_declared_laws() is None:
            return replace(self._get_law_tags(None), structure=structure)
        tags = self._get_law_tags(classes)
        return replace(tags, randomness='stochastic' if stochastic else tags.randomness, structure=structure)

    def _get_tags(self) -> Tags:
        """Return the tags of the laws the class lists.

        The tags are unknown law kinds when the class writes laws it does not list.
        """
        return self._get_law_tags(self._get_declared_laws())

    def _get_draws(self) -> bool:
        """Return whether the interaction draws.

        It draws, by `draws`, a random order of its agents, or random ties or picks.
        """
        return (
            self.draws
            or self._get_argument('schedule') in ('random-sequential', 'member')
            or 'random' in (self._get_argument('ties'), self._get_argument('pick'))
        )

    def _get_declared(self) -> Mapping[str, _DeclaredVariable]:
        """Return the numeric arguments of an interaction as parameters, by name.

        An argument annotated with a spec keeps its spec, and a role or a setting that is no number declares nothing.
        An `int` is an integer, a `float` a real, and a `complex` a complex parameter, such as the `c` of `z**2 + c`. A
        list or an array of numbers is a vector parameter of its length, such as the stiffness of a trap along each
        axis, and a square matrix of numbers a matrix parameter. The allowed values of an argument come from
        `Annotated`, as for the values of an element, such as `k: Annotated[float, RealSet.open(0, oo)] = 1.0` for a
        positive rate. The parameters keep the order of the arguments.
        """
        specs = self._get_specs()
        allowed = self._get_allowed()
        params = self.get_params(deep=False)
        declared = {}
        for name in inspect.signature(type(self)).parameters:
            value = params.get(name)
            if name in specs or name == 'label' or not self._is_numeric(value):
                continue
            vector, n_dim, tensor = self._get_shape_of(value)
            first = np.asarray(value).ravel()[0].item() if vector or tensor else value
            domain = allowed.get(name, self._get_domain_of(first))
            spec = _Parameter(domain=domain, vector=vector, n_dim=n_dim, tensor=tensor)
            declared[name] = _DeclaredVariable(self._get_matrix_entries(value, tensor), spec)
        return declared

    @classmethod
    def _get_roles(cls, *, single: bool = False) -> tuple[str, ...]:
        """Return the names of the arguments that bind elements.

        They come in the order of the constructor.

        With `single`, only the roles that bind one element, such as `target: Role`, and not several, such as
        `reactants: tuple[Role, ...]`, or Wiener processes.
        """
        return tuple(
            name
            for name, spec in cls._get_specs().items()
            if isinstance(spec, RoleBinding) and not (single and (spec.variadic or spec.noise))
        )

    @staticmethod
    def _is_numeric(value: object) -> bool:
        """Return whether a value is a number, or a vector or a square matrix of numbers.

        A boolean is no number. A vector or a matrix is a list or an array, so a tuple stays a setting, such as the
        offsets of a stencil.
        """
        if isinstance(value, bool):
            return False
        if isinstance(value, int | float | complex):
            return True
        if not isinstance(value, list | np.ndarray):
            return False
        try:
            array = np.asarray(value)
        except ValueError:
            return False
        numeric = np.issubdtype(array.dtype, np.number) and array.size > 0
        return numeric and BaseInteraction._get_shape_of(array)[1] is not None

    @classmethod
    def _get_allowed(cls) -> dict[str, object]:
        """Return the allowed values `Annotated` gives each argument, by name.

        A set, such as `{0, 1}`, is a finite set of values, and any other container of values, such as
        `RealSet.open(0, oo)`, is taken as it is.
        """
        allowed: dict[str, object] = {}
        for name, argument in inspect.signature(cls.__init__, eval_str=True).parameters.items():
            for item in getattr(cls._get_annotated(argument.annotation), '__metadata__', ()):
                if isinstance(item, set | frozenset):
                    allowed[name] = FiniteEnumeratedSet(sorted(item, key=str))
                elif hasattr(item, '__contains__') and not isinstance(item, str):
                    allowed[name] = item
        return allowed

    @staticmethod
    def _get_domain_of(value: complex) -> object:
        """Return the domain of a numeric argument: integers, reals, or complex numbers."""
        if isinstance(value, int):
            return ZZ
        return RR if isinstance(value, float) else CC

    @classmethod
    def _get_declared_laws(cls) -> tuple[type, ...] | None:
        """Return the law classes a class lists, or `None` when they are unknown."""
        for klass in cls.__mro__:
            if klass is BaseInteraction:
                return None
            if 'law_classes' in vars(klass):
                classes: tuple[type, ...] = vars(klass)['law_classes']
                return classes
        return None

    @staticmethod
    def _get_function_of(value: Expression) -> SymbolicFunction:
        """Return the function of time named after a symbol, real for a real symbol."""
        return _RealFunction(str(value)) if value.is_real() else function(str(value))

    @staticmethod
    def _get_functional(value: object, time: Expression, functions: dict[str, Expression]) -> object:
        """Return the symbols of states in a value of a role as functions of time.

        A complex state, written in its real and imaginary parts as `z_re + I * z_im`, has both parts as functions of
        time, so `z.diff(t)` is its derivative. A function of a real symbol is real, so its conjugate is itself.
        """
        if isinstance(value, SimpleNamespace):
            return SimpleNamespace(
                **{name: BaseInteraction._get_functional(item, time, functions) for name, item in vars(value).items()},
            )
        if isinstance(value, tuple):
            return tuple(BaseInteraction._get_functional(item, time, functions) for item in value)
        if isinstance(value, FreeModuleElement):
            return vector(SR, [BaseInteraction._get_functional(item, time, functions) for item in value])
        if isinstance(value, Expression) and value.is_symbol() and value is not time:
            functions[str(value)] = value
            return BaseInteraction._get_function_of(value)(time)
        if isinstance(value, Expression) and value.has(SR(I)):
            return value.subs(
                {item: BaseInteraction._get_functional(item, time, functions) for item in value.variables()},
            )
        return value

    @staticmethod
    def _get_state_of(value: Expression, time: Expression, symbols: Mapping[str, Expression], discrete: bool) -> object:
        """Return the state, derivative, lag, or delay a function of time stands for."""
        operator = value.operator()
        if isinstance(operator, FDerivativeOperator) and operator.function().name() in symbols:
            state = derivative(symbols[operator.function().name()], len(operator.parameter_set()))
        else:
            name = str(getattr(operator, 'name', lambda: '')())
            if name not in symbols:
                return None
            state = symbols[name]
        if len(value.operands()) != 1:
            return None
        shift = SR(time - value.operands()[0]).expand()
        if shift.is_trivial_zero():
            return state
        shift = SR(BaseInteraction._get_translated(shift, time, symbols, discrete))
        if discrete:
            return lag(state, shift)
        shortest = BaseInteraction._get_shortest(shift)
        return delayed(state, shift) if shortest is None else delayed(state, shift, shortest)

    @staticmethod
    def _get_shortest(shift: Expression) -> Expression | None:
        """Return the lower bound of a delay that reads states, or `None` for none.

        A delay clipped from below, such as `x(t=t - clip(tau, low=0.1))` for a delay `tau` that changes with the
        state, is never shorter than its bound, which bounds the steps of the solver. The shift is expanded and never
        simplified, since a clipped delay holds conditions that simplifying cannot read.
        """
        operator = shift.operator()
        if getattr(operator, 'name', lambda: '')() != 'where':
            return None
        condition, then, _ = shift.operands()
        bounded = condition.operator() is operator_lt and bool(SR(condition.rhs() - then).is_trivial_zero())
        return then if bounded else None

    @staticmethod
    def _get_translated(value: object, time: Expression, symbols: Mapping[str, Expression], discrete: bool) -> object:
        """Return a value with derivatives and shifts in time of states translated."""
        if isinstance(value, list | tuple):
            return type(value)(BaseInteraction._get_translated(item, time, symbols, discrete) for item in value)
        if isinstance(value, Mapping):
            return {
                BaseInteraction._get_translated(key, time, symbols, discrete): BaseInteraction._get_translated(
                    item,
                    time,
                    symbols,
                    discrete,
                )
                for key, item in value.items()
            }
        if isinstance(value, FreeModuleElement | Matrix):
            return value.apply_map(lambda item: BaseInteraction._get_translated(SR(item), time, symbols, discrete))
        if not isinstance(value, Expression) or value.operator() is None:
            return value
        state = BaseInteraction._get_state_of(value, time, symbols, discrete)
        if state is not None:
            return state
        operands = [BaseInteraction._get_translated(item, time, symbols, discrete) for item in value.operands()]
        return value.operator()(*operands)

    @staticmethod
    def _get_symbolic[ValueT](value: ValueT, time: Expression) -> ValueT:
        """Return a value with every state `x(t)` read as its symbol `x`.

        A derivative `x.diff(t, k)` becomes `derivative(x, k)`. Sage differentiates by symbols only, so a recipe that
        differentiates a function of the states, such as the gradient of a potential or the Euler-Lagrange equations of
        a Lagrangian, reads it in symbols first. A value is an expression, a vector, a tuple, or a namespace of them.
        """
        symbolic: object = value
        if isinstance(value, SimpleNamespace):
            symbolic = SimpleNamespace(
                **{name: BaseInteraction._get_symbolic(item, time) for name, item in vars(value).items()},
            )
        elif isinstance(value, tuple):
            symbolic = tuple(BaseInteraction._get_symbolic(item, time) for item in value)
        else:
            symbols: dict[str, Expression] = {}
            BaseInteraction._collect_states(value, time, symbols)
            if symbols:
                symbolic = BaseInteraction._get_translated(value, time, symbols, discrete=False)
        return cast('ValueT', symbolic)

    @staticmethod
    def _collect_states(value: object, time: Expression, symbols: dict[str, Expression]) -> None:
        """Add the symbol of every state a value reads as a function of time, by name."""
        if isinstance(value, FreeModuleElement | list | tuple | Matrix):
            for item in value.list() if isinstance(value, Matrix) else value:
                BaseInteraction._collect_states(item, time, symbols)
            return
        if not isinstance(value, Expression) or value.operator() is None:
            return
        operator = value.operator()
        if isinstance(operator, FDerivativeOperator):
            operator = operator.function()
        if isinstance(operator, SymbolicFunction) and value.operands() == [time]:
            symbols[operator.name()] = SR.var(operator.name())
            return
        for item in value.operands():
            BaseInteraction._collect_states(item, time, symbols)

    @staticmethod
    def _get_translated_value(
        value: object,
        time: Expression,
        symbols: Mapping[str, Expression],
        discrete: bool,
    ) -> object:
        """Return a frozen dataclass in a field of a law with the states of its own fields translated.

        The arguments of a `Call` are such fields. Any other value is returned as it is.
        """
        if not is_dataclass(value) or isinstance(value, type):
            return value
        fields = {item.name: getattr(value, item.name) for item in dataclass_fields(value) if item.init}
        translated = {
            name: BaseInteraction._get_translated(item, time, symbols, discrete) for name, item in fields.items()
        }
        changed = {name: item for name, item in translated.items() if item is not fields[name]}
        return replace(value, **changed) if changed else value

    @staticmethod
    def _get_replaced(law: BaseLaw, **params: object) -> BaseLaw:
        """Return a copy of a law with some fields replaced and the others shared.

        A deep copy would rebuild every Sage expression from its pickle, which can change its numbers, such as
        `1.0 * x` into `x`, and so merge branches of a table function that were apart. The copy shares them instead.
        """
        return replace(law, **params)

    @staticmethod
    def _get_law_in_states(law: BaseLaw, time: Expression, symbols: Mapping[str, Expression]) -> BaseLaw:
        """Return a law written with functions of time as a law of the states.

        The rules and the drive of a relaxation, such as the toppling and the grain of a sandpile, become laws of the
        states too.
        """
        if not symbols:
            return law
        discrete = isinstance(law, UpdateLaw)
        params = law._get_fields()
        translated = {
            name: (
                BaseInteraction._get_translated_value(item, time, symbols, discrete)
                if is_dataclass(item) and not isinstance(item, type)
                else BaseInteraction._get_translated(item, time, symbols, discrete)
            )
            for name, item in params.items()
            if name != 'label'
        }
        relaxation = relaxation_of(params.get('value'))
        if relaxation is not None:
            translated['value'] = relax(
                cast('Expression', translated['value']).operands()[0],
                [cast(BaseLaw, BaseInteraction._get_law_in_states(rule, time, symbols)) for rule in relaxation.rules],
                relaxation.stable,
                drive=[
                    cast(BaseLaw, BaseInteraction._get_law_in_states(item, time, symbols)) for item in relaxation.drive
                ],
                activity=relaxation.activity,
                max_iterations=relaxation.max_iterations,
            )
        changed = {name: item for name, item in translated.items() if item is not params[name]}
        return BaseInteraction._get_replaced(law, **changed) if changed else law

    @staticmethod
    def _get_normalized(law: BaseLaw) -> BaseLaw:
        """Return a law on a derivative of order `k` as a law on the state of order `k`.

        A rate law on the fractional derivative `fractional(x, alpha)` becomes a rate law on `x` of the order `alpha`,
        and a law on the derivatives of the components of a vector, such as `x.diff(t, 2)` for a position in the
        plane, becomes a law on the vector of the order of its derivatives. A law on a state itself has order 1. Laws
        of other classes, such as the terms of a flow, are kept as they are. A subclass of `RateLaw` or `NoiseLaw` is
        normalized as its base is.

        Args:
            law:
                The law to normalize.

        Returns:
            normalized:
                The law on the state of the order of its derivative, or the law itself.

        Raises:
            ValidationError:
                A fractional derivative is the target of a law other than a rate law, or of no state.
        """
        ordered = isinstance(law, _OrderedRateLaw | _OrderedNoiseLaw)
        if (
            ordered
            or not isinstance(law, RateLaw | NoiseLaw)
            or not isinstance(law.target, Expression | FreeModuleElement)
        ):
            return law
        if isinstance(law.target, FreeModuleElement):
            return BaseInteraction._get_normalized_vector(law)
        found = fractional_of(law.target)
        if found is not None:
            state, order = found
            if not isinstance(law, RateLaw) or not state.is_symbol():
                error_msg = (
                    f'A {law._get_name()} of {law.label!r} targets a fractional derivative, but only a RateLaw of a '
                    'state takes one, such as `RateLaw(fractional(s.target.x, 0.5), -s.k * s.target.x)`.'
                )
                raise ValidationError(error_msg)
            return BaseInteraction._get_ordered(law, state, 1 if order == 1 else order)
        if law.target.has(SR(I)):
            return BaseInteraction._get_normalized_complex(law)
        if law.target.operator() is not derivative:
            return BaseInteraction._get_ordered(law, law.target, 1)
        state, order = law.target.operands()
        return BaseInteraction._get_ordered(law, state, int(order))

    @staticmethod
    def _get_ordered(law: RateLaw | NoiseLaw, target: object, order: float | None) -> BaseLaw:
        """Return a rate or noise law on a state that keeps the order of its derivative.

        The new law shares the arguments of the law, such as its value, without copying them.
        """
        ordered = _OrderedNoiseLaw if isinstance(law, NoiseLaw) else _OrderedRateLaw
        return ordered(**{**law._get_fields(), 'target': target, 'order': order})

    @staticmethod
    def _get_normalized_complex(law: RateLaw | NoiseLaw) -> BaseLaw:
        """Return a law on the derivative of a complex state as a law on the state.

        The derivative `z.diff(t, k)` of a complex state is the sum of the derivatives of order `k` of its real and
        imaginary parts, so the law becomes a law on `z` of the order `k`. A target with no derivatives has order 1.
        """
        target = cast('Expression', law.target)
        found = target.find(derivative(SR.wild(0), SR.wild(1)))
        orders = {int(item.operands()[1]) for item in found}
        if len(orders) > 1:
            return law
        state = target.subs({item: item.operands()[0] for item in found})
        return BaseInteraction._get_ordered(law, state, orders.pop() if orders else 1)

    @staticmethod
    def _get_normalized_vector(law: RateLaw | NoiseLaw) -> BaseLaw:
        """Return a law on the derivatives of a vector as a law on the vector.

        The derivatives of order `k` of the components, such as `x.diff(t, 2)`, give the vector the order `k`. A target
        whose components are no derivatives of one order is kept as it is.
        """
        found = [
            item.operands() if isinstance(item, Expression) and item.operator() is derivative else None
            for item in law.target
        ]
        orders = {int(item[1]) for item in found if item is not None}
        if not found or None in found or len(orders) != 1:
            return law
        states = vector(SR, [item[0] for item in found if item is not None])
        return BaseInteraction._get_ordered(law, states, orders.pop())

    def _get_laws_of(self, inputs: object) -> Sequence[BaseLaw]:
        """Return the laws for a namespace, from a copy prepared on it."""
        if not isinstance(inputs, SimpleNamespace):
            error_msg = (
                f'{type(self).__name__} states its laws for the elements its roles bind, which its system gives it '
                f'when the system is prepared, not for {inputs!r}. Prepare the system that holds it.'
            )
            raise ValidationError(error_msg)
        time = getattr(inputs, 't', SR.var('t'))
        functions: dict[str, Expression] = {}
        roles = {
            name: self._get_functional(item, time, functions) if isinstance(item, SimpleNamespace | tuple) else item
            for name, item in vars(inputs).items()
        }
        functional = SimpleNamespace(**roles)
        prepared = copy.copy(self)
        try:
            prepared.prepare(functional)
        except AttributeError as error:
            name = error.name
            if name is None or error.obj is not functional:
                raise
            if not isinstance(self.get_params(deep=False).get(name), list | np.ndarray):
                raise
            raise self._get_unshaped_error(name) from error
        stated = prepared.laws_
        if self._get_within() is not None:
            stated = [item for law in stated for item in self._get_energy_forces(law, functional, time)]
        laws: list[BaseLaw] = []
        for law in stated:
            if not isinstance(law, BaseLaw):
                laws.append(law)
                continue
            rule = self._get_rule(law, roles, functional)
            if rule is not None:
                laws.append(rule)
                continue
            translated = self._get_law_in_states(law, time, functions)
            terms = (
                FlowTermLaw._get_terms(translated, self.label)
                if isinstance(translated, RateLaw | UpdateLaw)
                else [translated]
            )
            laws.extend(self._get_local_rule(self._get_normalized(term)) for term in terms)
        return laws

    def _get_energy_forces(
        self,
        law: BaseLaw,
        namespace: SimpleNamespace,
        time: Expression,
    ) -> list[BaseLaw]:
        """Return the forces of a pair energy on both members, or the law itself.

        An `ObjectiveLaw(V)` of an interaction that runs for pairs is the energy of the pair, not an objective to
        minimise. Each member feels the force `-dV/dx` on its position `x`, divided by its mass `m` when it has one,
        as the second derivative of `x`, such as `RateLaw(s.first.x.diff(s.t, 2), -dV/dx_first / s.first.m)`.

        Args:
            law:
                The law the interaction states for a pair.

            namespace:
                The namespace of the pair, with the members `first` and `second`.

            time:
                The symbol of the time.

        Returns:
            laws:
                The forces on both members for a pair energy, or a list of the law itself.

        Raises:
            ValidationError:
                The pair energy names targets or controls.
        """
        if not isinstance(law, ObjectiveLaw):
            return [law]
        if law.targets is not None or law.controls is not None:
            error_msg = (
                f'The pair energy of {self.label!r} names targets or controls. A pair energy acts on the positions of '
                'both members, such as `ObjectiveLaw(4 * (r**-12 - r**-6))`.'
            )
            raise ValidationError(error_msg)
        energy = SR(law.value)
        position = getattr(self, 'position', 'x')
        forces: list[BaseLaw] = []
        for role in (self._get_role('first'), self._get_role('second')):
            member = getattr(namespace, role)
            x = getattr(member, position)
            mass = getattr(member, 'm', 1)
            force = vector(SR, [-self._get_energy_partial(energy, component) / mass for component in x])
            forces.append(RateLaw(x.diff(time, 2), force))
        return forces

    @staticmethod
    def _get_energy_partial(value: Expression, component: Expression) -> Expression:
        """Return the partial derivative of a value along a function of time.

        The function is a component of a position, such as `x_0(t)`.
        """
        dummy = SR.symbol()
        return SR(value.subs({component: dummy}).diff(dummy).subs({dummy: component}))

    def _get_unshaped_error(self, name: str) -> ParameterShapeError:
        """Return the error of an array argument the laws read but no group shapes.

        An array argument is a parameter when it is a vector, a square matrix of 2 or 3 rows, or an array with one
        axis per role whose group has as many members, such as the interaction matrix of the species of a community.
        """
        shape = np.shape(self.get_params(deep=False)[name])
        error_msg = (
            f'{self.label}.{name} is an array of shape {shape}, which no group bound to a role of {self.label} shapes. '
            'Give a vector, a square matrix of 2 or 3 rows, or one axis per role whose group has as many members.'
        )
        return ParameterShapeError(error_msg)

    @staticmethod
    def _get_local_rule(law: BaseLaw) -> BaseLaw:
        """Return the local rule of an update law with a neighbourhood, or the law itself.

        An update law with a neighbourhood, such as `UpdateLaw(s.target.alive, rule, neighborhood=MOORE)`, runs as a
        local rule of the cells, with its lookup tables and fused lattice kernels.
        """
        if isinstance(law, UpdateLaw) and law.neighborhood is not None:
            law._check()
            return law._get_local_rule()
        return law

    def _get_rule(
        self,
        law: BaseLaw,
        roles: Mapping[str, object],
        system: SimpleNamespace | None = None,
    ) -> _RuleLaw | None:
        """Return the rule of agents or of the system that an update law states, or `None`.

        An update law whose target is a bound group, such as `UpdateLaw(s.target, move)`, is an agent rule: its value
        is a function `move(agent, system)` that reads and changes one member, and every member runs it at each step.
        An update law whose target is the namespace of the interaction itself, such as `UpdateLaw(s, brake)`, is a rule
        of the whole system: its value is a function `brake(system)` that runs once per step after the agents' rules.

        Args:
            law:
                The law the interaction states.

            roles:
                The value every role binds, by the name of the role.

            system:
                The namespace of the interaction itself, or `None`.

        Returns:
            rule:
                The rule of the agents or of the system, or `None` for a law that states none.

        Raises:
            ValidationError:
                The target is a group but the value is no function of an agent and the system, the target is the
                namespace of the interaction but the value is no function of the system, or the target is a namespace
                that no role binds.
        """
        if not isinstance(law, UpdateLaw) or not isinstance(law.target, SimpleNamespace):
            return None
        if law.target is system:
            rule = law.value
            if not callable(rule):
                error_msg = (
                    f'The update law of {self.label!r} on the whole system has the value {rule!r}. A rule of the '
                    'system is a function of the system, such as def brake(system): ...'
                )
                raise ValidationError(error_msg)
            return _RuleLaw(rule, law.phase, label=law.label)
        role = next((name for name, item in roles.items() if item is law.target), None)
        if role is None:
            error_msg = (
                f'An update law of {self.label!r} targets {law.target!r}, which no role binds. A rule targets the '
                'group of a role, such as UpdateLaw(s.target, move).'
            )
            raise ValidationError(error_msg)
        rule = law.value
        if not callable(rule):
            error_msg = (
                f'The update law of {self.label!r} on the group of {role!r} has the value {rule!r}. A rule is a '
                'function of one agent and the system, such as def move(agent, system): agent.x += 1.'
            )
            raise ValidationError(error_msg)
        return _RuleLaw(rule, law.phase, members=role, label=law.label)

    def prepare(self, context: BaseSpace | SimpleNamespace | None = None) -> Self:
        """Check the interaction, and set its laws in `laws_` on a namespace.

        The engine prepares a copy of the interaction on the namespace of every binding of its roles. Only a namespace
        reaches the hook `_prepare`, so a subclass reads its roles, the time, and its parameters there. On the space
        of its system, or on nothing, the interaction checks its arguments and learns no laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names, the space of the system, or `None`.

        Returns:
            self:
                The prepared interaction.

        Raises:
            SpaceError:
                A variant needs a kind of space the system does not have.
            ValidationError:
                An argument is invalid, named in the message.
        """
        if isinstance(context, SimpleNamespace):
            return super().prepare(context)
        self._prepare_on(context)
        return self

    def _prepare_on(self, space: BaseSpace | SimpleNamespace | None) -> None:
        """Check the interaction on the space of its system, learning no laws."""
        self._check()
        self._check_space(space if isinstance(space, BaseSpace) else None)
        self._prepared = True

    def _get_binding(self, role: str) -> object:
        """Return what a role binds, such as the label of an element.

        It is the argument of the same name, such as `target='ball'`.

        Args:
            role:
                The name of the role.

        Returns:
            binding:
                The label, labels, or entries the role binds, or `None` when it binds nothing.
        """
        return getattr(self, role, None)

    def _get_role(self, role: str) -> str:
        """Return the role a subclass binds in place of a role of its general interaction.

        It returns the name of the role.

        Args:
            role:
                The name of the role in the general interaction, such as `'source'` or `'target'`.

        Returns:
            name:
                The name of the role of the subclass, the role itself by default.
        """
        return role

    def _get_member(self, namespace: SimpleNamespace, role: str) -> SimpleNamespace:
        """Return the namespace of the element bound to a role of the general interaction.

        The role is read under its subclass name.

        Args:
            namespace:
                The namespace of the symbols the laws can use.

            role:
                The name of the role in the general interaction, such as `'source'` or `'target'`.

        Returns:
            member:
                The namespace bound to the name `_get_role` returns for the role.
        """
        member: SimpleNamespace = getattr(namespace, self._get_role(role))
        return member

    def _get_parameter(self, name: str) -> str:
        """Return the parameter a subclass reads in place of a general one.

        It returns the name of the parameter that the subclass reads in place of a parameter of its general interaction.

        Args:
            name:
                The name of the parameter in the general interaction, such as `'probability'`.

        Returns:
            parameter:
                The name of the parameter of the subclass, the name itself by default.
        """
        return name

    def _declares(self, name: str) -> bool:
        """Return whether the class declares a name as a parameter."""
        return isinstance(type(self)._get_specs().get(name), _Parameter)

    def _get_parameter_value(self, name: str, system: SystemViewProtocol) -> float:
        """Return the value of a parameter in an agent form.

        It is the plain attribute when the class does not declare the parameter.

        Args:
            name:
                The name of the parameter in the general interaction.

            system:
                The system view of the interaction.

        Returns:
            value:
                The value of the parameter of the system, or of the attribute of the interaction.
        """
        parameter = self._get_parameter(name)
        if self._declares(parameter):
            return system.get_parameter(parameter)
        return float(getattr(self, parameter))

    def _get_parameter_symbol(self, name: str, namespace: SimpleNamespace) -> object:
        """Return the symbol of a parameter in a symbolic form.

        It is the plain attribute when the class does not declare the parameter.

        Args:
            name:
                The name of the parameter in the general interaction.

            namespace:
                The namespace of the symbols the laws can use.

        Returns:
            symbol:
                The symbol of the parameter in the namespace, read also when a component other than the interaction
                declares it, or else the value of the attribute of the interaction.
        """
        parameter = self._get_parameter(name)
        if self._declares(parameter) or hasattr(namespace, parameter):
            return getattr(namespace, parameter)
        return getattr(self, parameter)

    def _check_variant(
        self,
        name: str,
        value: object,
        values: Collection[object],
        *,
        functions: bool = False,
        custom: bool = False,
    ) -> None:
        """Raise an error for a variant of no named value and of no other value it also takes.

        The variant is none of its named values, no function when it takes one, and no frozen dataclass when it takes
        one that a subclass handles.

        Args:
            name:
                The name of the variant argument, such as `'pairing'`.

            value:
                The value of the variant argument.

            values:
                The named values of the variant.

            functions:
                Whether the variant takes a function.

            custom:
                Whether the variant takes a frozen dataclass that a subclass handles, such as a rule of its own.

        Raises:
            ValidationError:
                The value is none of the named values and none of the other values the variant takes.
        """
        dataclass = custom and is_dataclass(value) and not isinstance(value, type)
        if dataclass or (functions and callable(value)) or any(value == item for item in values):
            return
        accepted = [*(repr(str(item)) for item in values), *(['a function'] if functions else [])]
        handled = ', or a frozen dataclass that a subclass handles' if custom else ''
        error_msg = f'Unknown {name} {value!r} of {self.label!r}. Use one of {", ".join(accepted)}{handled}.'
        raise ValidationError(error_msg)

    def _get_variant_error(self, value: object, name: str, method: str) -> ValidationError:
        """Return the error for a spec of a variant that no subclass runs.

        Args:
            value:
                The value of the variant argument.

            name:
                The name of the variant argument, such as `'rule'`.

            method:
                The private method a subclass overrides to run the spec.

        Returns:
            error:
                The error that names the variant and the method.
        """
        error_msg = (
            f'{type(self).__name__} {self.label!r} cannot run the {name} {value!r}. Write a subclass whose method '
            f'`{method}` runs it.'
        )
        return ValidationError(error_msg)

    def _check_option_params(
        self,
        name: str,
        params: object,
        option: str,
        value: object,
        keys: Collection[str],
    ) -> None:
        """Raise an error for option settings that are no dict or hold an unknown key.

        The settings `None` take the defaults of the option.

        Args:
            name:
                The name of the argument of the settings, such as `'rule_params'`.

            params:
                The settings, or `None`.

            option:
                The name of the option, such as `'rule'`.

            value:
                The chosen value of the option, such as `'stable'`.

            keys:
                The keys of the settings the chosen value takes.

        Raises:
            ValidationError:
                The settings are no dict or hold an unknown key.
        """
        params = {} if params is None else params
        if not isinstance(params, Mapping):
            error_msg = f'The {name} of {self.label!r} are {params!r}. Give a dict of the settings of the {option}.'
            raise ValidationError(error_msg)
        for key in params:
            if key not in keys:
                error_msg = (
                    f'Unknown key {key!r} in the {name} of {self.label!r}. The {option} {value!r} takes '
                    f'{", ".join(map(repr, keys)) or "no settings"}.'
                )
                raise ValidationError(error_msg)

    def _update_agents[T](
        self,
        system: SystemViewProtocol,
        schedule: str,
        get_next: Callable[[AgentViewProtocol, SystemViewProtocol], T],
        set_next: Callable[[AgentViewProtocol, T], None],
    ) -> None:
        """Set the next value of every agent of the target by the schedule.

        The agents update all at once or one after the other.

        Args:
            system:
                The system view of the interaction.

            schedule:
                `'synchronous'` for every agent from the values at the start of the rule, or `'sequential'` or
                `'random-sequential'` for one agent after the other, in their order or in a new random order, each
                reading the values the agents before it set.

            get_next:
                The function of an agent and the system view that returns its next value.

            set_next:
                The function that sets the next value of an agent.
        """
        agents = list(system.get_agents(self._get_role('target')))
        if schedule == 'synchronous':
            values = [get_next(agent, system) for agent in agents]
            for agent, value in zip(agents, values, strict=True):
                set_next(agent, value)
            return
        order = system.rng.permutation(len(agents)) if schedule == 'random-sequential' else range(len(agents))
        for index in order:
            agent = agents[int(index)]
            if agent.alive:
                set_next(agent, get_next(agent, system))

    def _pick_best(self, scores: npt.ArrayLike, ties: str, system: SystemViewProtocol) -> int:
        """Return the position of the largest score.

        It is the first one or one drawn uniformly among ties.

        Args:
            scores:
                The scores of the options, in their order.

            ties:
                `'first'` for the first of the largest scores, or `'random'` for one of them drawn uniformly.

            system:
                The system view of the interaction, whose random stream draws among ties.

        Returns:
            position:
                The position of the chosen option.
        """
        values = np.asarray(scores, dtype=float)
        best = np.flatnonzero(values == values.max())
        if ties == 'first':
            return int(best[0])
        return int(best[int(system.rng.integers(len(best)))])

    def _check_processes(self) -> None:
        """Raise an error for a role of Wiener processes that binds no valid tuple.

        The tuple is `(label, dimension, covariance)`.

        A role annotated with `WienerProcess`, or declared with `role(noise=True)`, binds a set of Wiener processes,
        such as `noise=('market', 2, None)`, so a path such as `'market'` binds nothing. The label is a string and the
        dimension a positive whole number.

        Raises:
            RoleError:
                A role of Wiener processes binds a value that is no tuple of three items, a label that is no string, or
                a dimension that is no positive whole number.
        """
        for name, spec in self._get_specs().items():
            if not isinstance(spec, RoleBinding) or not spec.noise:
                continue
            value = self._get_binding(name)
            if value is None:
                continue
            if not isinstance(value, tuple) or len(value) != WIENER_SIZE:
                error_msg = (
                    f'Interaction {self.label!r} binds its role of Wiener processes {name!r} to {value!r}. Give the '
                    f"tuple (label, dimension, covariance), such as {name}=('market', 1, None), and give one label to "
                    'several interactions to share the processes.'
                )
                raise RoleError(error_msg)
            label, dimension, _ = value
            if not isinstance(label, str):
                error_msg = (
                    f'Interaction {self.label!r} binds Wiener processes to {name!r} with the label {label!r}, which is '
                    'no string.'
                )
                raise RoleError(error_msg)
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
                error_msg = (
                    f'Interaction {self.label!r} binds the Wiener processes {label!r} to {name!r} with the dimension '
                    f'{dimension!r}. Give a positive whole number.'
                )
                raise RoleError(error_msg)

    def _check_states(self) -> None:
        """Raise an error for a type with states or adaptive parameters without a shape.

        The type declares the states or the adaptive parameters.
        """
        specs = self._get_specs()
        states = [name for name, spec in specs.items() if isinstance(spec, _State)]
        adaptive = [
            name
            for name, spec in specs.items()
            if isinstance(spec, _Parameter) and spec.adaptive and spec.shape is None
        ]
        if adaptive:
            error_msg = (
                f'{type(self).__name__} declares {", ".join(adaptive)} as parameters that laws change, but an '
                'interaction holds no values that change. Declare them on the element that holds them.'
            )
            raise ValidationError(error_msg)
        if states:
            error_msg = (
                f'{type(self).__name__} declares the states {", ".join(states)}, but an interaction holds no values '
                'that change. Put a value of a link, such as its weight, in an element on the edges of a network, '
                '`Element(..., on="edges")`.'
            )
            raise ValidationError(error_msg)

    def _check_grid(self, name: str, value: object, space: BaseSpace | None, alternative: str) -> None:
        """Raise an error for a variant that needs cells or nodes in a continuous space.

        The variant needs the cells of a grid or the nodes of a network.

        Args:
            name:
                The name of the variant argument, such as `'pairing'`.

            value:
                The value of the variant argument.

            space:
                The space of the system.

            alternative:
                The variant or argument that runs in a continuous space.

        Raises:
            SpaceError:
                The space is continuous.
        """
        if not isinstance(space, ContinuousSpace):
            return
        error_msg = (
            f'The {name} {value!r} of {self.label!r} needs the cells of a grid or the nodes of a network, but the '
            f'system has a continuous space. Use {alternative}.'
        )
        raise SpaceError(error_msg)

    def _check_partners(self, candidates: object, space: BaseSpace | None) -> None:
        """Raise an error for candidate partners among cells or nodes.

        The error is for a continuous space.
        """
        if isinstance(candidates, str) and candidates in GRID_CANDIDATES:
            self._check_grid('candidates', candidates, space, 'a radius, `candidates=<radius>`')

    @classmethod
    def _get_law_classes(cls) -> tuple[type[BaseLaw], ...]:
        """Return the law classes the class lists.

        There are none when no class lists them.
        """
        for klass in cls.__mro__:
            if 'law_classes' in vars(klass):
                classes: tuple[type[BaseLaw], ...] = vars(klass)['law_classes']
                return classes
        return ()

    @staticmethod
    def _get_accepted(kinds: Sequence[tuple[type, ...]]) -> tuple[type, ...]:
        """Return the classes that some law accepts, none when a law accepts any class."""
        if not all(kinds):
            return ()
        return tuple(dict.fromkeys(kind for classes in kinds for kind in classes))

    @classmethod
    def _get_state_arguments(cls, role: RoleBinding) -> tuple[str, ...]:
        """Return the arguments that name the states a role of one element reads.

        They follow from the type hints.

        Such an argument holds names of states, such as `states: tuple[str, ...]`, which may name derivatives with
        primes, such as `("x", "x'")`. A role of several elements or of Wiener processes reads none.
        """
        if role.variadic or role.noise:
            return ()
        hints = inspect.signature(cls.__init__, eval_str=True).parameters.items()
        return tuple(name for name, argument in hints if cls._is_state_names(argument.annotation))

    @classmethod
    def _is_state_names(cls, annotation: object) -> bool:
        """Return whether a type hint holds names of states, as `tuple[str, ...]` does."""
        hint = cls._get_annotated(annotation)
        origin, args = get_origin(hint), get_args(hint)
        if origin is Union or origin is UnionType:
            return any(cls._is_state_names(arg) for arg in args)
        return origin is tuple and args == (str, Ellipsis)

    def _get_state_names(self, names: Sequence[str]) -> tuple[str, ...]:
        """Return the states that declared names mean.

        They are the names an argument holds, or else the names themselves.
        """
        found: list[str] = []
        for name in names:
            value = getattr(self, name, name)
            if isinstance(value, str):
                found.append(value)
            elif isinstance(value, Mapping | list | tuple):
                found += [item for item in value if isinstance(item, str)]
        return tuple(dict.fromkeys(found))

    def _runs_on_edges(self) -> bool:
        """Return whether the laws run once per edge of a network, false by default."""
        return False

    def _runs_on_hyperedges(self) -> bool:
        """Return whether the laws run once per hyperedge of a network, false by default."""
        return False

    def _get_hyperedge_size(self) -> int | None:
        """Return the size of the hyperedges the laws run on, or `None` for every size."""
        return None

    def _get_layer(self) -> str | None:
        """Return the layer of the network the laws run along, or `None` for its graph."""
        return None

    def _get_within(self) -> BaseNeighborhood | None:
        """Return the neighbourhood of the pairs the laws run for, or `None` for no pairs."""
        return None

    def _get_grouping(self) -> tuple[str, int, str] | None:
        """Return the kind, size, and reduction of the groups the laws run on, or `None`."""
        return None

    def _check_space(self, space: BaseSpace | None) -> None:
        """Raise an error for a variant the space of the system cannot run.

        There is none by default.

        Args:
            space:
                The space of the system, or `None`.
        """

    def _check(self) -> None:
        """Raise an error for a declaration or an argument the interaction cannot take.

        It checks the label, the declared specs, the states and the roles of Wiener processes. A subclass checks its
        own arguments after `super()._check()`, which `prepare` calls on every context before a namespace reaches
        `_prepare`.

        Raises:
            ValidationError:
                The type declares states, or an argument is invalid, named in the message.
        """
        super()._check()
        self._check_states()
        self._check_processes()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Start the laws of a binding.

        A subclass sets its laws in `laws_`, reading the roles, the time `t`, and the parameters from the namespace.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: Sequence[BaseLaw] = []

    def get_requirements(self) -> RequirementsResult:
        """Return what the interaction needs.

        It needs the element kinds and states of its roles, and its laws' time and space.

        Returns:
            requirements:
                The roles by name, with the states each reads for the values of this interaction, the law classes
                the class lists, and the classes of time and of space these laws run in.

        Examples:
            >>> from skcomplex.core.components.interactions import Interaction
            >>> from skcomplex.core.components.laws import RateLaw
            >>> growth = Interaction('growth', roles={'target': 'rabbits'}, laws=lambda s: [RateLaw(s.target.n, 1.0)])
            >>> list(growth.get_requirements().roles)
            ['target']
        """
        laws = self._get_law_classes()
        needs = [law.get_requirements() for law in laws]
        return RequirementsResult(
            time=self._get_accepted([need.time for need in needs]),
            space=self._get_accepted([need.space for need in needs]),
            sites=any(need.sites for need in needs),
            roles={
                name: replace(spec, states=self._get_state_names(spec.states or self._get_state_arguments(spec)))
                for name, spec in self._get_component_specs().items()
                if isinstance(spec, RoleBinding)
            },
            laws=laws,
        )
