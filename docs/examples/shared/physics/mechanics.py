"""Mechanics realizations shared by the physics scripts.

The package holds the swing of a pendulum, the equations of Hamilton and Lagrange, and the Poisson brackets and Noether
charges of a mechanical system.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, cos, matrix, oo, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet
from sklearn.base import clone

from shared.general.mechanics import EulerLagrangeInteraction
from skcomplex.analysis import InvariantsResult, express, invariants
from skcomplex.analysis.types import DataSource
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.types import Target
from skcomplex.errors import AnalysisError, ValidationError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, PerMember, check_random_state


class HamiltonianInteraction(Interaction):
    """An interaction that moves canonical pairs by Hamilton's equations.

    A Hamiltonian `H` is the total energy of a system as a function of its coordinates `q` and momenta `p`. The
    interaction gives Hamilton's equations `q' = dH/dp` and `p' = -dH/dq`, one rate per coordinate and per momentum. The
    coordinates and momenta are states of every label argument that names one element or group, `target` by default, and
    they pair in order. The rates of one state add, so a coupling between two oscillators is an interaction of its own
    whose Hamiltonian holds only the coupling energy. Dissipation or forcing is a `DynamicLaw` with a `rate` on the
    momenta in an interaction of its own.

    Unlike `EulerLagrangeInteraction`, which takes coordinates and velocities, it takes coordinates and momenta and
    gives first order rates, which symplectic solvers keep on the surface of constant energy. Choose it when the energy
    is known in canonical form and long runs must conserve it.

    It appears in many fields. Planets orbit a star, atoms vibrate in a molecule, and charged particles move in a
    magnetic trap by Hamilton's equations.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'orbit'`.

        target:
            The path of the element or group whose states are the canonical pairs.

        coordinates:
            The name of the state of order 1 that is a coordinate, or the names of several states.

        momenta:
            The name of the state of order 1 that is the momentum of the coordinate, or the names of several states in
            the order of the coordinates.

        hamiltonian:
            A function of the namespace that returns the Hamiltonian.

        constants:
            The model constants the Hamiltonian reads, by name, such as `{'G': 1.0}`, or `None`. The Hamiltonian reads
            them as `s.get_value('<name>')`, and a system lists them as `<label>__<name>`.

    Raises:
        ValidationError:
            A state is not a name, the coordinates and the momenta differ in count, the Hamiltonian is not callable,
            or a coordinate and its momentum differ in size. Preparing a system raises it too when another law gives
            a coordinate a rate of a higher derivative.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        coordinates: str | Sequence[str] = 'q',
        momenta: str | Sequence[str] = 'p',
        hamiltonian: Callable[[SimpleNamespace], object] | None = None,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.target = target
        self.coordinates = coordinates
        self.momenta = momenta
        self.hamiltonian = hamiltonian

    def _get_names(self, names: str | Sequence[str]) -> tuple[str, ...]:
        """Return the names of the states of one side of the canonical pairs."""
        return (names,) if isinstance(names, str) else tuple(names)

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The type declares states, a state is not a name, the coordinates and the momenta differ in count, or
                the Hamiltonian is not callable.
        """
        super()._check()
        for side, value in (('coordinates', self.coordinates), ('momenta', self.momenta)):
            names = self._get_names(value)
            if not names or not all(isinstance(name, str) and name.isidentifier() for name in names):
                error_msg = f'The {side} of {self.label!r} are {value!r}. Give names of states.'
                raise ValidationError(error_msg)
        coordinates, momenta = self._get_names(self.coordinates), self._get_names(self.momenta)
        if len(coordinates) != len(momenta):
            unpaired = coordinates[len(momenta) :] or momenta[len(coordinates) :]
            error_msg = (
                f'{type(self).__name__} {self.label!r} pairs the coordinates {coordinates} with the momenta {momenta}, '
                f'so {", ".join(unpaired)} has no partner. Give one momentum per coordinate.'
            )
            raise ValidationError(error_msg)
        if self.hamiltonian is not None and not callable(self.hamiltonian):
            error_msg = f'The hamiltonian of {self.label!r} is {self.hamiltonian!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the canonical pairs, after checking the states and the Hamiltonian.

        Args:
            context:
                The namespace of the elements it names, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = self._get_canonical_laws(context)

    def _get_hamiltonian(self, namespace: SimpleNamespace) -> object:
        """Return the Hamiltonian.

        This is the hook a subclass overrides to derive it from its constants.
        """
        if self.hamiltonian is None:
            error_msg = f'{type(self).__name__} {self.label!r} has no Hamiltonian. Give a function of the namespace.'
            raise ValidationError(error_msg)
        return self.hamiltonian(namespace)

    def _get_members(self) -> list[str]:
        """Return the paths of the members whose states are canonical pairs.

        These are the members of every label argument of one path.
        """
        return [getattr(self, name) for name in self._get_roles(single=True)]

    def _get_pairs(self, namespace: SimpleNamespace) -> list[tuple[Target, Target]]:
        """Return the canonical pairs of every member.

        It checks that each coordinate matches its momentum.
        """
        pairs = []
        names = list(zip(self._get_names(self.coordinates), self._get_names(self.momenta), strict=True))
        for member in self._get_members():
            for coordinate, momentum in names:
                q, p = namespace.get_value(f'{member}.{coordinate}'), namespace.get_value(f'{member}.{momentum}')
                if len(self._get_components(q)) != len(self._get_components(p)):
                    error_msg = (
                        f'The coordinate {coordinate} and the momentum {momentum} of {self.label!r} differ in size. '
                        'Give a momentum of the size of its coordinate.'
                    )
                    raise ValidationError(error_msg)
                pairs.append((q, p))
        return pairs

    def _get_components(self, state: Target) -> list[Expression]:
        """Return the components of a state, the state itself for a scalar."""
        return list(state) if isinstance(state, FreeModuleElement) else [state]

    def _get_derivative(self, hamiltonian: Expression, state: Target) -> Target:
        """Return the derivative of the Hamiltonian with respect to a state.

        For a vector state, it returns that of every component.
        """
        if isinstance(state, FreeModuleElement):
            return vector(SR, [self._get_partial(hamiltonian, component) for component in state])
        return self._get_partial(hamiltonian, state)

    @staticmethod
    def _get_partial(hamiltonian: Expression, state: Expression) -> Expression:
        """Return the partial derivative of the Hamiltonian with respect to a scalar state.

        A state that is a function of the time, such as `q(t)`, stands in for a symbol while the derivative is taken.
        """
        if state.is_symbol():
            return hamiltonian.diff(state)
        symbol = SR.symbol()
        return hamiltonian.subs({state: symbol}).diff(symbol).subs({symbol: state})

    def _get_canonical_laws(self, namespace: SimpleNamespace) -> list[DynamicLaw]:
        """Return the rate of every coordinate, `dH/dp`, and of every momentum, `-dH/dq`.

        Args:
            namespace:
                The view of the interaction, which reads the states of its members and its constants by path.

        Returns:
            laws:
                The rate laws of the coordinates and the momenta.
        """
        pairs = self._get_pairs(namespace)
        hamiltonian = SR(self._get_hamiltonian(namespace))
        laws: list[DynamicLaw] = []
        for q, p in pairs:
            laws.append(DynamicLaw(target=q, rate=self._get_derivative(hamiltonian, p)))
            laws.append(DynamicLaw(target=p, rate=-self._get_derivative(hamiltonian, q)))
        return laws


TOLERANCE = 1e-9


@dataclass(frozen=True)
class NoetherResult:
    """A result of `noether`, whether a symmetry leaves a system unchanged and its conserved charge.

    Args:
        invariant:
            Whether the Hamiltonian, or else the Lagrangian, is unchanged to first order by the symmetry.

        remainder:
            The first-order change of the Hamiltonian or the Lagrangian under the symmetry, zero when it is invariant.

        charge:
            The Noether charge of the symmetry, conserved when the symmetry leaves the system unchanged.
    """

    invariant: bool
    remainder: Expression
    charge: Expression


def poisson_brackets(source: DataSource, expressions: Sequence[Observable]) -> dict[tuple[str, str], Expression]:
    """Return the Poisson bracket of every pair of expressions of a mechanical system.

    The bracket is `{f, g} = sum df/dq dg/dp - df/dp dg/dq`, summed over the canonical pairs of the system's
    `HamiltonianInteraction`s. The expressions are `Observable`s whose expression is a function of the namespace of
    the system, where `s.<element>.<state>` is the symbol of a state.

    Args:
        source:
            The system, or a trajectory of it.

        expressions:
            The expressions to bracket.

    Returns:
        brackets:
            A mapping from every pair of labels to the bracket of their expressions.

    Raises:
        AnalysisError:
            The system has no Hamiltonian interaction, or an expression is not one of the system.
    """
    base = invariants(source, expressions=expressions)
    pairs = _get_pairs(base, _get_system(source))
    values = {expression.label: express(base.namespace, expression) for expression in expressions}
    return {
        (first, second): sum(_get_bracket_terms(values[first], values[second], pairs), SR(0)).simplify_full()
        for first, second in itertools.combinations(values, 2)
    }


def noether(
    source: DataSource,
    generator: Callable[[SimpleNamespace], Mapping[str, object]],
    *,
    label: str = 'symmetry',
    samples: int = 16,
    random_state: int | np.random.Generator | None = None,
) -> NoetherResult:
    """Return whether a symmetry leaves a mechanical system unchanged, and its Noether charge.

    The Hamiltonian is the sum of those of the system's `HamiltonianInteraction`s, and the Lagrangian the sum of those
    of its `EulerLagrangeInteraction`s. The symmetry leaves the system unchanged when the first-order change of the
    Hamiltonian, or else of the Lagrangian, under its variation simplifies to zero, or vanishes within a tolerance at
    random states when simplification does not decide. The charge is `sum p dq` for a Hamiltonian and
    `sum dL/dq' dq` for a Lagrangian, with the variation of the velocities `dq' = sum_j d(dq)/dq_j q_j'`.

    The symmetry is given by its generator, the infinitesimal variation of the coordinates it moves: a function of the
    namespace of the system, where `s.<element>.<state>` is the symbol of a state, that maps the path of every
    coordinate it moves, such as `'body.q'`, to its variation `dq`, an expression for a scalar state or a vector for a
    vector state.

    Args:
        source:
            The system, or a trajectory of it.

        generator:
            The function of the namespace of the system that returns the variation of every coordinate the symmetry
            moves.

        label:
            The name of the symmetry in the errors, such as `'rotation'`.

        samples:
            The number of random states of the numeric check.

        random_state:
            The seed or generator of the random states.

    Returns:
        result:
            Whether the symmetry leaves the system unchanged, the first-order change, and the Noether charge.

    Raises:
        AnalysisError:
            The generator is not callable, the label is empty, a variation has another number of components than
            its state, or the system has neither a Hamiltonian nor an Euler-Lagrange interaction.
    """
    if not label:
        error_msg = 'The label of the symmetry of noether is empty. Give it a name, such as `rotation`.'
        raise AnalysisError(error_msg)
    if not callable(generator):
        error_msg = (
            f'The generator of the symmetry {label!r} of noether is {generator!r}. Give a function of the namespace '
            'that maps the path of every coordinate it moves to its variation.'
        )
        raise AnalysisError(error_msg)
    base = invariants(source)
    system = _get_system(source)
    variations = _get_variations(base.namespace, generator, label)
    if _get_hamiltonians(system):
        hamiltonian = _get_hamiltonian(base, system)
        terms = [hamiltonian.diff(item) * dq for item, dq in variations.items()]
        charge = sum((p * variations[q] for q, p in _get_pairs(base, system) if q in variations), SR(0))
    else:
        terms, charge = _get_lagrangian_change(base, system, variations)
    remainder = sum(terms, SR(0)).simplify_full()
    invariant = bool(remainder.is_zero()) or (
        not remainder.is_numeric() and _vanishes(base, terms, check_random_state(random_state), samples)
    )
    return NoetherResult(invariant, SR(0) if invariant else remainder, SR(charge).simplify_full())


def _get_system(source: DataSource) -> System:
    """Return the `System` of a source, the one a ready-made system builds from a copy of it."""
    if isinstance(source, System):
        return source
    if not isinstance(source, BaseSystem):
        error_msg = f'Brackets and symmetries are derived from a system, not from {type(source).__name__}.'
        raise AnalysisError(error_msg)
    return clone(source).prepare().system_


def _components(value: object) -> list[Expression]:
    """Return the components of a scalar or vector value as expressions."""
    return [SR(item) for item in value] if isinstance(value, FreeModuleElement | list | tuple) else [SR(value)]


def _get_interaction_namespace(base: InvariantsResult, interaction: BaseInteraction) -> SimpleNamespace:
    """Return the namespace an interaction reads, with the namespaces of the elements it names and its constants.

    It reads a value by path as the view of a law does, such as `get_value('body.q', order=1)`.
    """
    roles: dict[str, object] = {}
    for name in interaction.get_requirements().roles:
        value = interaction._get_binding(name)
        if isinstance(value, str):
            roles[name] = express(base.namespace, value)
        elif isinstance(value, Sequence) and value:
            roles[name] = tuple(express(base.namespace, item) for item in value)
    own = getattr(base.namespace, interaction.label, SimpleNamespace())
    time = base.namespace.t

    def get_value(path: str, *, order: int = 0, **options: object) -> object:
        del options
        head, dot, name = path.partition('.')
        if path == 'time':
            value = time
        elif dot and head == interaction.label:
            value = getattr(own, name)
        else:
            value = getattr(own, path) if not dot and hasattr(own, path) else express(base.namespace, path)
        return value.diff(time, order) if order else value

    return SimpleNamespace(**vars(own), **roles, t=time, get_value=get_value)


def _get_hamiltonians(system: System) -> list[HamiltonianInteraction]:
    """Return the Hamiltonian interactions of the system."""
    return [item for item in system.components if isinstance(item, HamiltonianInteraction)]


def _get_pairs(base: InvariantsResult, system: System) -> list[tuple[Expression, Expression]]:
    """Return the canonical pairs of the Hamiltonian interactions of the system, every pair once."""
    pairs: list[tuple[Expression, Expression]] = []
    for interaction in _get_hamiltonians(system):
        for q, p in interaction._get_pairs(_get_interaction_namespace(base, interaction)):
            for pair in zip(_components(q), _components(p), strict=True):
                if pair not in pairs:
                    pairs.append(pair)
    if not pairs:
        error_msg = (
            'The system has no canonical pairs, which come from a HamiltonianInteraction. Write its dynamics with a '
            'HamiltonianInteraction.'
        )
        raise AnalysisError(error_msg)
    return pairs


def _get_hamiltonian(base: InvariantsResult, system: System) -> Expression:
    """Return the Hamiltonian of the system, the sum of those of its Hamiltonian interactions."""
    return sum(
        (
            SR(interaction._get_hamiltonian(_get_interaction_namespace(base, interaction)))
            for interaction in _get_hamiltonians(system)
        ),
        SR(0),
    )


def _get_bracket_terms(
    first: Expression,
    second: Expression,
    pairs: list[tuple[Expression, Expression]],
) -> list[Expression]:
    """Return the terms of the Poisson bracket of two expressions over canonical pairs."""
    return [term for q, p in pairs for term in (first.diff(q) * second.diff(p), -first.diff(p) * second.diff(q))]


def _get_variations(
    namespace: SimpleNamespace,
    generator: Callable[[SimpleNamespace], Mapping[str, object]],
    label: str,
) -> dict[Expression, Expression]:
    """Return the variation of every component the generator of a symmetry moves."""
    variations: dict[Expression, Expression] = {}
    for path, variation in generator(namespace).items():
        states, changes = _components(express(namespace, path)), _components(variation)
        if len(states) != len(changes):
            error_msg = (
                f'The symmetry {label!r} varies {path} by {len(changes)} components for {len(states)}. Give '
                'one variation per component.'
            )
            raise AnalysisError(error_msg)
        variations.update(dict(zip(states, changes, strict=True)))
    return variations


def _get_lagrangian(base: InvariantsResult, system: System) -> tuple[Expression, dict[Expression, Expression]]:
    """Return the Lagrangian of the system in the symbols of its states, and the velocity of every coordinate.

    The velocity of a coordinate is its rate in the first-order equations of the system.
    """
    lagrangian, velocities = SR(0), {}
    first_order = base.derivatives
    for interaction in system.components:
        if not isinstance(interaction, EulerLagrangeInteraction):
            continue
        own = _get_interaction_namespace(base, interaction)
        for name in interaction.get_requirements().roles:
            member = getattr(own, name)
            if not isinstance(member, SimpleNamespace):
                continue
            for state in interaction._get_names():
                positions = _components(getattr(member, state))
                velocities.update({position: first_order[position] for position in positions})
        lagrangian += interaction._get_lagrangian_of(own, velocities)
    if not velocities:
        error_msg = (
            'The system has neither a HamiltonianInteraction nor an EulerLagrangeInteraction, so it has no Hamiltonian '
            'or Lagrangian to check a symmetry against.'
        )
        raise AnalysisError(error_msg)
    return lagrangian, velocities


def _get_lagrangian_change(
    base: InvariantsResult,
    system: System,
    variations: dict[Expression, Expression],
) -> tuple[list[Expression], Expression]:
    """Return the terms of the first-order change of the Lagrangian under variations, and the Noether charge."""
    lagrangian, velocities = _get_lagrangian(base, system)
    terms, charge = [], SR(0)
    for item, dq in variations.items():
        terms.append(lagrangian.diff(item) * dq)
        if item not in velocities:
            continue
        momentum = lagrangian.diff(velocities[item])
        terms += [momentum * dq.diff(other) * velocity for other, velocity in velocities.items()]
        charge += momentum * dq
    return terms, charge


def _vanishes(base: InvariantsResult, terms: list[Expression], rng: np.random.Generator, samples: int) -> bool:
    """Return whether a sum of terms vanishes, relative to the size of its terms, at random states."""
    found = False
    for _ in range(samples):
        draws = rng.uniform(-1, 1, len(base.derivatives))
        point = {item: SR(float(value)) for item, value in zip(base.derivatives, draws, strict=True)}
        point |= {**base.constants, SR(base.namespace.t): SR(float(rng.uniform()))}
        values = np.array([complex(SR(term).subs(point)) for term in terms])
        if not np.isfinite(values).all():
            continue
        if abs(values.sum()) > TOLERANCE * max(1.0, float(np.abs(values).sum())):
            return False
        found = True
    return found


class LagrangianInteraction(Interaction):
    """Motion of mechanical coordinates from the Euler-Lagrange equations of a Lagrangian `L`.

    Every coordinate `q` follows `d/dt (dL/dq') - dL/dq + dD/dq' = Q`, with the Rayleigh dissipation `D` and the
    generalized force `Q`. The equations are linear in the accelerations, so the interaction solves them and gives the
    acceleration of every coordinate. A subclass returns its coordinates from `_get_coordinates`, its Lagrangian from
    `_get_lagrangian`, and may return a dissipation from `_get_dissipation` and forces from `_get_forces`. It is the
    swing of a pendulum, the precession of a gyroscope, or the sway of a crane with its load.

    Args:
        label:
            The label of the interaction.
    """

    @abstractmethod
    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the coordinates, each a state of a named element as a function of time.

        Args:
            context:
                The view of the interaction, which reads the components, the time, and the constants by path.

        Returns:
            coordinates:
                The coordinates.
        """

    @abstractmethod
    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian of the positions and the velocities of the coordinates.

        Args:
            context:
                The view of the interaction, which reads the components, the time, and the constants by path.

            positions:
                A symbol for the position of every coordinate.

            velocities:
                A symbol for the velocity of every coordinate.

        Returns:
            lagrangian:
                The Lagrangian.
        """

    def _get_dissipation(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Rayleigh dissipation, zero by default.

        Args:
            context:
                The view of the interaction, which reads the components, the time, and the constants by path.

            positions:
                A symbol for the position of every coordinate.

            velocities:
                A symbol for the velocity of every coordinate.

        Returns:
            dissipation:
                The dissipation.
        """
        return SR(0)

    def _get_forces(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> list[Expression]:
        """Return the generalized force on every coordinate, zero by default.

        Args:
            context:
                The view of the interaction, which reads the components, the time, and the constants by path.

            positions:
                A symbol for the position of every coordinate.

            velocities:
                A symbol for the velocity of every coordinate.

        Returns:
            forces:
                The generalized forces.
        """
        return [SR(0)] * len(positions)

    def _get_frozen(self, context: SimpleNamespace) -> dict[Expression, Expression]:
        """Return a symbol for every value of a named element, which the derivative in time then leaves alone.

        The values of the elements are functions of time until the laws fix which of them are states, so only the
        coordinates, given as symbols, and the time itself may change with time in the equations.
        """
        frozen: dict[Expression, Expression] = {}
        time = context.get_value('time')
        for name in self._get_roles(single=True):
            for value in vars(context.get_value(getattr(self, name))).values():
                if isinstance(value, Expression) and value.has(time):
                    frozen[value] = SR.symbol(f'_frozen_{len(frozen)}')
        return frozen

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of every coordinate from the Euler-Lagrange equations.

        Args:
            context:
                The view of the interaction, which reads the components, the time, and the constants by path.
        """
        super()._prepare(context)
        t = context.get_value('time')
        coordinates = self._get_coordinates(context)
        count = len(coordinates)
        positions = [SR.symbol(f'_position_{index}') for index in range(count)]
        velocities = [SR.symbol(f'_velocity_{index}') for index in range(count)]
        accelerations = [SR.symbol(f'_acceleration_{index}') for index in range(count)]
        frozen = self._get_frozen(context)
        lagrangian = SR(self._get_lagrangian(context, positions, velocities)).subs(frozen)
        dissipation = SR(self._get_dissipation(context, positions, velocities)).subs(frozen)
        forces = [SR(force).subs(frozen) for force in self._get_forces(context, positions, velocities)]
        equations = []
        for position, velocity, force in zip(positions, velocities, forces, strict=True):
            momentum = lagrangian.diff(velocity)
            change = momentum.diff(t) + sum(
                momentum.diff(other) * speed + momentum.diff(speed) * acceleration
                for other, speed, acceleration in zip(positions, velocities, accelerations, strict=True)
            )
            equations.append(change - lagrangian.diff(position) + dissipation.diff(velocity) - force)
        inertia = matrix(SR, [[equation.diff(item) for item in accelerations] for equation in equations])
        rest = vector(SR, [equation.subs(dict.fromkeys(accelerations, 0)) for equation in equations])
        solution = inertia.solve_right(-rest)
        back = {
            **{symbol: value for value, symbol in frozen.items()},
            **dict(zip(positions, coordinates, strict=True)),
            **{velocity: item.diff(t) for velocity, item in zip(velocities, coordinates, strict=True)},
        }
        self.laws_ = [
            DynamicLaw(target=item.diff(t, 2), rate=value.subs(back))
            for item, value in zip(coordinates, solution, strict=True)
        ]


class PendulumSwingInteraction(LagrangianInteraction):
    """Motion of a pendulum, the Euler-Lagrange equation of `L = m l² θ'² / 2 + m g l cos θ`.

    The equation is Newton's law `m l² θ'' = -m g l sin θ` for the angle `θ` of the target. The interaction holds the
    mass `m` of the bob and the length `l` of the rod of every pendulum, which the other forces on the pendulum read as
    `s.get_value('<label>.mass')` and `s.get_value('<label>.length')`, under the gravity `g`.


    Args:
        label:
            The label of the interaction.

        target:
            The path of the pendulum.

        mass:
            The mass of the bob of every pendulum, or one number for all.

        length:
            The length of the rod of every pendulum, or one number for all.

        g:
            The gravitational acceleration.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        mass: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
        length: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mass = mass
        self.length = length
        self.g = g

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angle of the pendulum."""
        return [context.get_value(f'{self.target}.theta')]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian `m l² θ'² / 2 + m g l cos θ` of the pendulum.

        Args:
            context:
                The view of the interaction, which reads the pendulum, the time, and the constants by path.

            positions:
                The symbol of the angle.

            velocities:
                The symbol of the angular velocity.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        mass, length, g = context.get_value('mass'), context.get_value('length'), context.get_value('g')
        return mass * length**2 * velocities[0] ** 2 / 2 + mass * g * length * cos(positions[0])


__all__: list[str] = [
    'HamiltonianInteraction',
    'LagrangianInteraction',
    'NoetherResult',
    'PendulumSwingInteraction',
    'noether',
    'poisson_brackets',
]
