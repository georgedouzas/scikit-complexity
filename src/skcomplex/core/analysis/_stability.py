"""Derive the stability of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace
from typing import Self

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, matrix, pi, solve
from sage.structure.element import Matrix
from sage.symbolic.operators import add_vararg
from scipy import optimize

from .._tags import AnalysisTags, Tags, carry_tags
from ..components.interactions import BaseInteraction
from ..components.laws import RateLaw
from ..components.spaces import LatticeSpace
from ..engine._utils import binding_of, bound_labels, components_of, declarations_of, default_of, symbol
from ..engine.compile import BasePass
from ..engine.compile._pass_compiler import PassCompiler
from ..engine.problems import BaseProblem, CompositeSystem, FieldElement, Problem
from ..enums import FormKind, VariableKind
from ..errors import AnalysisError
from ..systems import System
from ..types import Array, ComplexArray
from ._base import _composite, _get_kind_params, _get_system, _read_system, _validate_source
from ._groups import _Expansion
from ._symbolic import _declare_domains
from ._utils import get_general_problem
from .types import DataSource, Point

KINDS: dict[str, dict[str, object]] = {
    'fixed-points': {'parameters': None, 'points': None},
    'dispersion': {'at': None},
}
OPERATOR_NAMES = ('laplacian', 'partial', 'upwind', 'inverse_helmholtz', 'convolve', 'shifted')
EIGENVALUE = symbol('_eigenvalue_')
DERIVATIVE = '_derivative_{}_'
ZERO = 1e-9
MEMBER_LIMIT = 64
SOLVE_LIMIT = 32
BRANCH_LIMIT = 8
ROOT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class _Dynamics:
    """First-order equations of a system.

    They hold its state symbols, their right sides, and its parameter values.
    """

    problem: Problem
    names: list[str]
    symbols: list[Expression]
    rates: list[Expression]
    parameters: dict[Expression, float]
    discrete: bool

    @property
    def time(self) -> Expression:
        """Time symbol of the equations."""
        return self.problem.time

    @staticmethod
    def _check_groups(problem: Problem) -> None:
        """Raise an error for a group above the member limit or a weighted reduction.

        The weighted reduction is one read by an element set.
        """
        for element in problem.elements:
            if element.members is not None and element.members > MEMBER_LIMIT:
                error_msg = (
                    f'The group {element.path} has {element.members} members, above the limit of {MEMBER_LIMIT} '
                    'members that symbolic analysis expands into one equation each. Analyse a smaller group.'
                )
                raise AnalysisError(error_msg)
        for reduction in problem.reductions:
            if reduction.weights is not None and reduction.entry.members is None and reduction.weights.shape[0] > 1:
                error_msg = (
                    f'A weighted reduction over {reduction.group} is read by an element set, which symbolic analysis '
                    'does not expand. Build the readers as a group.'
                )
                raise AnalysisError(error_msg)

    @staticmethod
    def _expand_groups(
        problem: Problem,
        parameter_values: npt.NDArray[np.float64],
    ) -> tuple[list[str], list[Expression], list[Expression], dict[Expression, float]]:
        """Return the equations of a problem with group members and reductions expanded.

        Every member and every reduction is written out.

        Args:
            problem:
                The compiled problem.

            parameter_values:
                The parameter vector whose values the member parameters take.

        Returns:
            expansion:
                The state component names, their symbols, their right sides, and the values of the member parameters.

        Raises:
            AnalysisError:
                A group has more members than the limit, or an element set reads a weighted reduction.
        """
        _Dynamics._check_groups(problem)
        expansion = _Expansion(parameter_values).prepare(problem)
        names: list[str] = []
        symbols: list[Expression] = []
        rates: list[Expression] = []
        for name, item in problem.equation_symbols.items():
            rate = SR(problem.equations[name])
            entry_name = name.partition('[')[0]
            entry = problem.states.get_entry(entry_name)
            if entry.members is None:
                placeholders = expansion.apply((set(), 0)).expansion_
                names.append(name)
                symbols.append(item)
                rates.append(rate.subs(placeholders) if placeholders else rate)
                continue
            column = components_of(problem.symbols[entry_name]).index(item)
            owner = entry_name.rpartition('.')[0]
            own = {
                other.name
                for layout in (problem.states, problem.parameters)
                for other in layout.entries
                if other.name.rpartition('.')[0] == owner
            } | set(problem.get_member_parameters(owner))
            for member in range(entry.rows):
                mapping = expansion.apply((own, member)).expansion_
                names.append(entry.component_names[member * entry.columns + column])
                symbols.append(mapping[item])
                rates.append(rate.subs(mapping))
        return names, symbols, rates, expansion.values_

    @staticmethod
    def _get_problem_of(
        system: CompositeSystem | BaseProblem,
        parameters: Mapping[str, float] | None = None,
    ) -> tuple[Problem, npt.NDArray[np.float64]]:
        """Return the compiled problem of an ODE system or a map, and its parameters.

        Args:
            system:
                The system, or the problem compiled from one.

            parameters:
                The values of parameters by name that replace their initial values, or `None` for none.

        Returns:
            problem:
                The compiled problem, and its parameter vector with the given values.

        Raises:
            AnalysisError:
                The system is not an ODE or a discrete map, reads delayed states, or a parameter is unknown.
        """
        problem = get_general_problem(system, 'Linear stability')
        if problem.form not in {FormKind.ODE, FormKind.DISCRETE}:
            error_msg = f'Only ODE systems and maps have a vector field to analyse, but the system is a {problem.form}.'
            raise AnalysisError(error_msg)
        if problem.delays:
            error_msg = (
                'The system reads delayed states, so its state space is infinite-dimensional and it has no vector '
                'field of finitely many states. Analyse its trajectories instead.'
            )
            raise AnalysisError(error_msg)
        values = problem.initial_parameters.copy()
        for name, value in (parameters or {}).items():
            if not problem.parameters.has(name):
                error_msg = (
                    f'{name} is not a parameter. Available parameters are: {", ".join(problem.parameters.names)}.'
                )
                raise AnalysisError(error_msg)
            values[problem.parameters.get_entry(name).indices] = value
        return problem, values

    @staticmethod
    def _is_expandable(problem: Problem) -> bool:
        """Check whether symbolic analysis can write out every equation of a problem.

        It cannot for a group above the member limit, or for laws that apply the operators of fields.
        """
        names = '|'.join(OPERATOR_NAMES)
        operators = any(re.search(rf'\b({names})\(', str(item)) for item in problem.equations.values())
        large = any(element.members is not None and element.members > MEMBER_LIMIT for element in problem.elements)
        return not operators and not large

    @staticmethod
    def _check_expanded(problem: Problem, rates: list[Expression]) -> None:
        """Raise an error for a per-member symbol left generic in an expanded equation.

        Every member reads its own symbol of a value held per member, so a generic symbol left over would silently
        take the value of the first member.

        Args:
            problem:
                The compiled problem whose groups were expanded.

            rates:
                The right sides of the expanded equations.

        Raises:
            AnalysisError:
                A rate still reads the generic symbol of a value held per member.
        """
        generic = {
            item: entry.name
            for layout in (problem.states, problem.parameters)
            for entry in layout.entries
            if entry.members is not None and entry.name in problem.symbols
            for item in components_of(problem.symbols[entry.name])
        }
        placeholders = {kernel.symbol: kernel.group for kernel in (*problem.reductions, *problem.neighbourhoods)}
        unread = sorted(
            {
                f'{item} over {placeholders[item]}'
                for rate in rates
                for item in SR(rate).variables()
                if item in placeholders
            },
        )
        if unread:
            error_msg = (
                f'The equations still read the reduction {", ".join(unread)} after writing out the members, so its '
                'value would count as a constant. Bind the interaction that reads it to the group it reduces over.'
            )
            raise AnalysisError(error_msg)
        left = sorted({generic[item] for rate in rates for item in SR(rate).variables() if item in generic})
        if left:
            error_msg = (
                f'The equations still read {", ".join(left)} for the whole group after writing out its members, so '
                'symbolic analysis cannot tell which member each value belongs to. Bind the interaction that holds '
                'the value to the group of the states it changes.'
            )
            raise AnalysisError(error_msg)

    @classmethod
    def _get_dynamics_of(
        cls,
        system: CompositeSystem | BaseProblem,
        parameters: Mapping[str, float] | None = None,
    ) -> Self:
        """Return the first-order equations of a system.

        The parameters are at their current values.

        Args:
            system:
                The system, or the problem compiled from one.

            parameters:
                The values of parameters by name that replace their initial values, or `None` for none.

        Returns:
            dynamics:
                The names, symbols, and right sides of the first-order equations, with the values of the parameters.

        Raises:
            AnalysisError:
                The system is not an ODE or a discrete map, has callable laws or sums over members into single elements,
                or has a group of more than 64 members.
        """
        problem, values = cls._get_problem_of(system, parameters)
        if problem.has_callables or problem.has_group_sums:
            error_msg = (
                'The system has callable laws or sums over group members into single elements, which have no symbolic '
                'vector field. Write the sums as reductions, or analyse one member.'
            )
            raise AnalysisError(error_msg)
        current = {}
        for entry in problem.parameters.entries:
            if entry.members is not None:
                continue
            for column, item in enumerate(components_of(problem.symbols[entry.name])):
                current[item] = float(values[entry.start + column])
        names, symbols, rates, members = cls._expand_groups(problem, values)
        cls._check_expanded(problem, rates)
        return cls(
            problem=problem,
            names=names,
            symbols=symbols,
            rates=rates,
            parameters={**current, **members},
            discrete=problem.form == FormKind.DISCRETE,
        )


@dataclass(frozen=True)
class StabilityResult:
    """A result of `stability`, the linear stability of a system.

    It holds the Jacobian, the nullclines, and the fixed points with their classes, or the growth rate of every wave of
    a field, such as a stable node at the carrying capacity of logistic growth. It reports whether a steady state of an
    epidemic, a chemical reactor, or a power grid returns after a small push.

    Read more in the user guide, under Analyse.

    Args:
        names:
            The state component names, in the order of the rows of the Jacobian, set for `'fixed-points'`.

        jacobian:
            The Sage matrix of the partial derivatives of the right sides by the states, set for `'fixed-points'`.

        divergence:
            The trace of the Jacobian, 0 for volume-preserving flows, set for `'fixed-points'`.

        nullclines:
            A mapping from state component name to its nullcline as a Sage relation, where its rate is 0 or where it
            is its own next value, set for `'fixed-points'`.

        fixed_points:
            One mapping from state component name to its value per point, the fixed points found or the given points,
            set for `'fixed-points'`.

        eigenvalues:
            The eigenvalues of the Jacobian at every point, set for `'fixed-points'`.

        classifications:
            The class of every point: `stable node`, `stable focus`, `unstable node`, `unstable focus`, `saddle`,
            `centre`, or `marginal` for flows, and `stable`, `unstable`, `saddle`, or `marginal` for maps, set for
            `'fixed-points'`.

        wavenumbers:
            The wave vector of every mode, one row per mode, set for `'dispersion'`.

        magnitudes:
            The length of every wave vector, set for `'dispersion'`.

        growth_rates:
            The largest real part of the eigenvalues of the linearisation at every mode, set for `'dispersion'`.

        frequencies:
            The imaginary part of the leading eigenvalue at every mode, nonzero for travelling or oscillating modes, set
            for `'dispersion'`.

        uniform:
            The uniform state the system is linearised around, by state name, set for `'dispersion'`.

        band:
            The lengths of the wave vectors whose modes grow, set for `'dispersion'`.

    See Also:
        stability: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import stability
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> stability(system, kind_params={'points': [{'population.x': 100.0}]}).classifications
        ['stable node']
    """

    names: list[str] | None = None
    jacobian: Matrix | None = None
    divergence: Expression | None = None
    nullclines: dict[str, Expression] | None = None
    fixed_points: list[dict[str, Expression | float]] | None = None
    eigenvalues: list[npt.NDArray[np.complex128]] | None = None
    classifications: list[str] | None = None
    wavenumbers: Array | None = None
    magnitudes: Array | None = None
    growth_rates: Array | None = None
    frequencies: Array | None = None
    uniform: dict[str, float] | None = None
    band: Array | None = None


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('system')))
def stability(
    source: DataSource,
    *,
    kind: str = 'fixed-points',
    kind_params: Mapping[str, object] | None = None,
) -> StabilityResult:
    """Return the linear stability of a system, of one kind.

    A fixed point is a state that does not change, where every rate is 0 for a flow or every state equals its next
    value for a map, and it is stable when a small push dies out, such as the carrying capacity of logistic growth.
    The stability of every point comes from the eigenvalues of the Jacobian there, evaluated at the parameter values.
    It decides whether a steady state of an epidemic, a chemical reactor, or a power grid returns after a small push.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The system, its compiled problem, or a trajectory of it for `'fixed-points'`, and the system for
            `'dispersion'`.

        kind:
            What to return. `'fixed-points'` gives the fixed points of a flow or a map, their linear stability, and the
            Jacobian, nullclines, and divergence. Sage solves the equations symbolically, and when it finds no closed
            form, roots are searched numerically from a grid of starting points with the parameters at their values.
            The fixed points found are those real at the parameter values, so a root whose imaginary part there exceeds
            `1e-9` relative to its size is dropped, and the given `points` are analysed as given. The fixed points of a
            periodic state, one with a declared period or whose rates are unchanged by a shift of `2 pi`, cover one
            period, with points that differ by whole periods reported once.
            `'dispersion'` gives the growth rate of every Fourier mode of a system of one field, a site group on a
            periodic lattice whose laws are rate laws. The laws are linearised symbolically around a uniform state,
            and every Laplacian, nested ones included, becomes its eigenvalue on a Fourier mode of the lattice,
            `Σ (2 cos(k h) - 2) / h²` for finite differences and `-|k|²` for a spectral field. A `partial` along an
            axis becomes `i sin(k h) / h` for central differences and `i k` for a spectral field, so a derivative of
            order `n` is `(i k)^n`. Without `at`, the uniform state is the fixed point of the laws nearest the mean
            initial values.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. The fixed points
            read `parameters`, values of parameters by dotted path that replace the system's values, substituted
            before solving, without which the symbolic fixed points keep the parameters as symbols, and `points`, the
            points whose stability to analyse, each a mapping from state component name to its value, symbolic or
            numeric, or from a group state name to one value per member, such as `{'elements.x': [1.2, -0.6]}`, or
            `None` for every fixed point found. Sums, means, and counts over the neighbours of a fixed network are
            written out per member. The dispersion relation reads `at`, its uniform state by state name, or `None` for
            the nearest fixed point.

    Returns:
        result:
            The Jacobian, nullclines, and fixed points with their classes, or the dispersion relation.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, or the system has no form of the kind.

    See Also:
        linearization: Gives the linear state space system of a system near an operating point.
        lyapunov: Gives the rates at which nearby runs of a system separate.

    Examples:
        >>> from skcomplex.core.analysis import stability
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> well = Interaction('well', roles={'target': 'wells'},
        ...     laws=lambda s: [RateLaw(s.target.x, s.target.x - s.target.x**3)])
        >>> system = System(elements=[Element('wells', values={'x': [0.0, 0.0]}, n_members=2)], interactions=[well])
        >>> point = {'wells.x': [1.0, -1.0]}
        >>> stability(system, kind_params={'points': [point]}).classifications
        ['stable node']
    """
    _validate_source(stability, source)
    system = _get_system(source)
    source = _composite(system)
    params = _get_kind_params('stability', kind, kind_params, KINDS)
    if kind == 'dispersion':
        if not isinstance(system, System) or not isinstance(source, CompositeSystem):
            error_msg = f'A dispersion relation is computed from a system, not from {type(system).__name__}.'
            raise AnalysisError(error_msg)
        declared = PassCompiler().prepare(source).system_
        waves, magnitudes, growth_rates, frequencies, uniform = _dispersion_relation(declared, params['at'])
        return StabilityResult(
            wavenumbers=waves,
            magnitudes=magnitudes,
            growth_rates=growth_rates,
            frequencies=frequencies,
            uniform=uniform,
            band=np.unique(np.round(magnitudes[growth_rates > 0], 12)),
        )
    parameters, points = params['parameters'], params['points']
    dynamics = _Dynamics._get_dynamics_of(_read_system(source), parameters)
    jacobian = matrix(SR, [[rate.diff(item) for item in dynamics.symbols] for rate in dynamics.rates])
    nullclines = {
        name: (rate - item if dynamics.discrete else rate) == 0
        for name, item, rate in zip(dynamics.names, dynamics.symbols, dynamics.rates, strict=True)
    }
    fixed_points = (
        _sort_points(dynamics, _find_points(dynamics, substitute=bool(parameters)))
        if points is None
        else [_split_point(dynamics, item) for item in points]
    )
    eigenvalues = [_eigenvalues_at(dynamics, jacobian, point) for point in fixed_points]
    return StabilityResult(
        names=dynamics.names,
        jacobian=jacobian,
        divergence=jacobian.trace().simplify_full(),
        nullclines=nullclines,
        fixed_points=fixed_points,
        eigenvalues=eigenvalues,
        classifications=[_classify(values, discrete=dynamics.discrete) for values in eigenvalues],
    )


def _split_point(dynamics: _Dynamics, point: Mapping[str, object]) -> dict[str, Expression | float]:
    """Return a point with one value per state component name.

    A group state given by its name, such as `{'elements.x': [1.2, -0.6, -1.0, -1.0]}`, is split into its components,
    `elements.x[0]` to `elements.x[3]`, row by row.

    Args:
        dynamics:
            The first-order equations, whose names are the state components.

        point:
            The point, by component name or by group state name.

    Returns:
        point:
            The point by component name.

    Raises:
        AnalysisError:
            A group state is given with a number of values other than its number of components.
    """
    split: dict[str, Expression | float] = {}
    for name, value in point.items():
        if name in dynamics.names or isinstance(value, str) or not isinstance(value, Sequence | np.ndarray):
            split[name] = value
            continue
        components = [item for item in dynamics.names if item.startswith(f'{name}[')]
        values = list(np.asarray(value, dtype=object).ravel())
        if len(values) != len(components):
            error_msg = (
                f'The point gives {len(values)} values of {name}, which has {len(components)} components. Give one '
                'value per component, or each component by its name.'
            )
            raise AnalysisError(error_msg)
        split.update(zip(components, values, strict=True))
    return split


def _is_periodic(item: Expression, sides: list[Expression]) -> bool:
    """Check that a state enters the equations, all unchanged by a shift of `2 pi`."""
    reading = [side for side in sides if item in SR(side).variables()]
    shift = {item: item + 2 * pi}
    return bool(reading) and all(
        not side.is_polynomial(item) and (side.subs(shift) - side).simplify_full().is_trivial_zero() for side in reading
    )


def _get_periods(dynamics: _Dynamics, sides: list[Expression]) -> dict[int, Expression]:
    """Return the period of every periodic state by index, declared or else `2 pi`."""
    declared = {
        name: entry.period
        for entry in dynamics.problem.states.entries
        if entry.period is not None
        for name in entry.component_names
    }
    periods = {}
    for index, (name, item) in enumerate(zip(dynamics.names, dynamics.symbols, strict=True)):
        if name in declared:
            period = declared[name]
            periods[index] = 2 * pi if math.isclose(period, 2 * math.pi) else SR(period)
        elif _is_periodic(item, sides):
            periods[index] = 2 * pi
    return periods


def _is_root(dynamics: _Dynamics, sides: list[Expression], values: Sequence[Expression]) -> bool:
    """Check that every equation vanishes at values, symbolically or numerically."""
    location = dict(zip(dynamics.symbols, values, strict=True))
    for side in sides:
        value = SR(side).subs(location)
        if value.simplify_full().is_trivial_zero():
            continue
        try:
            number = complex(value.subs(dynamics.parameters))
        except TypeError:
            return False
        if abs(number) > ZERO:
            return False
    return True


def _get_branches(
    dynamics: _Dynamics,
    sides: list[Expression],
    point: Mapping[str, Expression | float],
    periods: Mapping[int, Expression],
) -> list[dict[str, Expression | float]]:
    """Return a point and its reflections in the periodic states that are roots."""
    values = [SR(point[name]) for name in dynamics.names]
    choices = [
        [value, periods[index] / 2 - value, -value, periods[index] / 2 + value] if index in periods else [value]
        for index, value in enumerate(values)
    ]
    return [
        dict(zip(dynamics.names, candidate, strict=True))
        for candidate in itertools.product(*choices)
        if _is_root(dynamics, sides, candidate)
    ]


def _is_same(
    dynamics: _Dynamics,
    point: Mapping[str, Expression | float],
    other: Mapping[str, Expression | float],
    periods: Mapping[int, Expression],
) -> bool:
    """Check that two points are equal, periodic states up to whole periods."""
    for index, name in enumerate(dynamics.names):
        difference = SR(point[name]) - SR(other[name])
        try:
            number = float(difference.subs(dynamics.parameters))
        except TypeError:
            if not difference.simplify_full().is_trivial_zero():
                return False
            continue
        if index in periods:
            period = float(periods[index])
            number -= period * round(number / period)
        if abs(number) > ROOT_TOLERANCE:
            return False
    return True


def _find_points(dynamics: _Dynamics, *, substitute: bool) -> list[dict[str, Expression | float]]:
    """Return the real fixed points, over one period of periodic states."""
    substitution = {item: value for item, value in dynamics.parameters.items() if substitute}
    _declare_domains([*dynamics.symbols, *dynamics.parameters], dynamics.parameters)
    sides = [
        (rate - item if dynamics.discrete else rate).subs(substitution)
        for item, rate in zip(dynamics.symbols, dynamics.rates, strict=True)
    ]
    bound = _get_bezout_bound(dynamics.rates, dynamics.symbols)
    try:
        solved = bound is None or bound <= SOLVE_LIMIT
        solutions = solve([side == 0 for side in sides], dynamics.symbols, solution_dict=True) if solved else []
    except (TypeError, ValueError, NotImplementedError):
        solutions = []
    found = [
        {name: solution[item] for name, item in zip(dynamics.names, dynamics.symbols, strict=True)}
        for solution in solutions
        if _is_point(solution, dynamics.symbols) and _is_real(solution.values(), dynamics.parameters)
    ]
    periods = _get_periods(dynamics, sides)
    if not periods:
        return found or _numeric_points(dynamics, periods)
    if len(periods) <= BRANCH_LIMIT:
        found = [branch for point in found for branch in _get_branches(dynamics, sides, point, periods)]
    distinct: list[dict[str, Expression | float]] = []
    for point in [*found, *_numeric_points(dynamics, periods)]:
        if not any(_is_same(dynamics, point, other, periods) for other in distinct):
            distinct.append(point)
    return distinct


def _sort_points(
    dynamics: _Dynamics,
    points: list[dict[str, Expression | float]],
) -> list[dict[str, Expression | float]]:
    """Return fixed points sorted by their values, in the order of the state names.

    The values are those at the parameter values.

    The values are rounded to 10 decimals for the order only, and a value that stays symbolic sorts by its text after
    the numbers, so the order is the same in every process.
    """

    def get_key(point: Mapping[str, Expression | float]) -> tuple[tuple[int, float, str], ...]:
        key = []
        for name in dynamics.names:
            value = SR(point[name]).subs(dynamics.parameters)
            try:
                key.append((0, round(float(value), 10), ''))
            except TypeError:
                key.append((1, 0.0, str(value)))
        return tuple(key)

    return sorted(points, key=get_key)


def _eigenvalues_at(dynamics: _Dynamics, jacobian: Matrix, point: Point) -> npt.NDArray[np.complex128]:
    """Return the eigenvalues of the Jacobian at a point.

    The parameters are at their values, a float as the exact decimal it is written as, so `2 - 3.2` is -1.2.
    """
    location = {item: SR(point[name]) for name, item in zip(dynamics.names, dynamics.symbols, strict=True)}
    exact = {item: _get_exact(value) for item, value in dynamics.parameters.items()}
    numbers = {**location, **exact}
    values = jacobian.subs(location)
    numeric = np.array(
        [[complex(SR(entry).subs(numbers)) for entry in row] for row in values.rows()],
        dtype=complex,
    )
    return np.linalg.eigvals(numeric)


def _get_exact(value: object) -> object:
    """Return a float as the exact rational of its decimal, other values unchanged."""
    if not isinstance(value, float):
        return value
    fraction = Fraction(repr(value))
    return SR(fraction.numerator) / fraction.denominator


def _is_point(solution: Mapping[Expression, Expression], symbols: list[Expression]) -> bool:
    """Check that a solution fixes every state.

    The free parameters `r1`, `r2` of solution families do not count.
    """
    free = {str(item) for value in solution.values() for item in SR(value).variables()}
    return all(item in solution for item in symbols) and not any(re.fullmatch(r'r\d+', name) for name in free)


def _is_real(values: Iterable[Expression], parameters: Mapping[Expression, float]) -> bool:
    """Check that values are real within `ZERO` at the parameter values, or symbolic."""
    for value in values:
        try:
            number = complex(SR(value).subs(parameters))
        except TypeError:
            continue
        if abs(number.imag) > ZERO * max(1.0, abs(number)):
            return False
    return True


def _get_bezout_bound(rates: list[Expression], symbols: list[Expression]) -> int | None:
    """Return the bound of Bézout on the solutions of polynomial equations, or `None`.

    It is `None` for equations that are not polynomial in the states. The bound is the product of the total degrees in
    the states, such as 81 for four coupled cubics, whose symbolic solve takes too long.
    """
    bound = 1
    for rate in rates:
        expanded = SR(rate).expand()
        if not all(expanded.is_polynomial(item) for item in symbols):
            return None
        terms = expanded.operands() if expanded.operator() is add_vararg else [expanded]
        bound *= max(1, *(sum(int(term.degree(item)) for item in symbols) for term in terms))
    return bound


def _numeric_points(dynamics: _Dynamics, periods: Mapping[int, Expression]) -> list[dict[str, Expression | float]]:
    """Return fixed points found numerically, periodic states within one period."""
    values = [
        rate.subs(dynamics.parameters) - (item if dynamics.discrete else 0)
        for item, rate in zip(dynamics.symbols, dynamics.rates, strict=True)
    ]
    functions = [value.function(*dynamics.symbols) for value in values]
    found: list[npt.NDArray[np.float64]] = []
    rng = np.random.default_rng(0)
    starts = rng.uniform(-10, 10, (50, len(dynamics.symbols)))
    lengths = {index: float(period) for index, period in periods.items()}
    for index, length in lengths.items():
        starts[:, index] = rng.uniform(-length / 2, length / 2, len(starts))
    for start in starts:
        result = optimize.root(lambda point: [float(function(*point)) for function in functions], start)
        root = result.x
        for index, length in lengths.items():
            root[index] = (root[index] + length / 2) % length - length / 2
        if result.success and not any(np.allclose(root, other, atol=ROOT_TOLERANCE) for other in found):
            found.append(root)
    return [dict(zip(dynamics.names, map(float, point), strict=True)) for point in found]


def _classify_map(eigenvalues: npt.NDArray[np.complex128]) -> str:
    """Return the stability class of a fixed point of a map from its eigenvalues."""
    moduli = np.abs(eigenvalues)
    if np.all(moduli < 1 - ZERO):
        return 'stable'
    if np.all(moduli > 1 + ZERO):
        return 'unstable'
    return 'saddle' if np.any(moduli < 1 - ZERO) and np.any(moduli > 1 + ZERO) else 'marginal'


def _classify(eigenvalues: npt.NDArray[np.complex128], *, discrete: bool) -> str:
    """Return the stability class of a fixed point from its eigenvalues."""
    if discrete:
        return _classify_map(eigenvalues)
    scale = max(1.0, float(np.abs(eigenvalues).max()))
    real = eigenvalues.real / scale
    oscillating = bool(np.any(np.abs(eigenvalues.imag) > ZERO * scale))
    if np.all(real < -ZERO):
        return 'stable focus' if oscillating else 'stable node'
    if np.all(real > ZERO):
        return 'unstable focus' if oscillating else 'unstable node'
    if np.any(real > ZERO) and np.any(real < -ZERO):
        return 'saddle'
    return 'centre' if oscillating and np.all(np.abs(real) <= ZERO) else 'marginal'


def _with_eigenvalue(expression: Expression, eigenvalue: Expression) -> Expression:
    """Return an expression with every Laplacian and derivative as a multiplication.

    A Laplacian becomes its eigenvalue, and `partial` along an axis the symbol of that axis, nested ones included.
    """
    operator = expression.operator()
    if operator is None:
        return expression
    name = getattr(operator, 'name', lambda: '')()
    operands = expression.operands()
    if name == 'laplacian':
        return eigenvalue * _with_eigenvalue(operands[0], eigenvalue)
    if name == 'partial':
        return symbol(DERIVATIVE.format(int(operands[1]))) * _with_eigenvalue(operands[0], eigenvalue)
    if name in OPERATOR_NAMES:
        error_msg = f'The dispersion relation linearises laplacian and partial only, but a law applies {name}.'
        raise AnalysisError(error_msg)
    return operator(*[_with_eigenvalue(item, eigenvalue) for item in operands])


def _laplacian_eigenvalues(field: FieldElement, lattice: LatticeSpace, waves: Array) -> Array:
    """Return the eigenvalue of the field's Laplacian at every wave vector.

    It is that of its discretization.
    """
    spacings = np.asarray(lattice.spacings_, dtype=float)
    if field.discretization == 'spectral':
        return -np.sum(waves**2, axis=1)
    return np.sum((2 * np.cos(waves * spacings) - 2) / spacings**2, axis=1)


def _derivative_eigenvalues(field: FieldElement, lattice: LatticeSpace, waves: Array) -> ComplexArray:
    """Return the eigenvalue of the field's derivative along every axis.

    It is `i k` for a spectral field and `i sin(k h) / h` for central differences, one row per wave vector and one
    column per axis.
    """
    spacings = np.asarray(lattice.spacings_, dtype=float)
    values = waves if field.discretization == 'spectral' else np.sin(waves * spacings) / spacings
    return np.asarray(1j * values, dtype=np.complex128)


def _bound_interactions(system: CompositeSystem, field: FieldElement) -> list[BaseInteraction]:
    """Return the interactions of a system whose every role binds one field.

    An error is raised for another.
    """
    bound = []
    for interaction in system.interactions:
        labels = [
            label
            for name in declarations_of(interaction, VariableKind.ROLE)
            for label in bound_labels(binding_of(interaction, name) or ())
        ]
        if not labels or any(label != field.label for label in labels):
            error_msg = f'The interaction {interaction.label} binds a component other than the field {field.label}.'
            raise AnalysisError(error_msg)
        bound.append(interaction)
    return bound


def _single_field(system: CompositeSystem) -> tuple[FieldElement, LatticeSpace, list[BaseInteraction]]:
    """Return the one field of a system, its periodic lattice, and its interactions.

    The interactions are those bound to the field. An error is raised when there is none.
    """
    fields = [element for element in system.elements if isinstance(element, FieldElement)]
    if len(fields) != 1 or len(system.elements) != 1 or system.systems:
        error_msg = 'The dispersion relation takes a system of one field on a lattice.'
        raise AnalysisError(error_msg)
    field = fields[0]
    if not isinstance(field.space, LatticeSpace) or field.space._get_edges() != 'periodic':
        error_msg = f'The field {field.label} is not on a periodic lattice, so its modes are not Fourier modes.'
        raise AnalysisError(error_msg)
    interactions = _bound_interactions(system, field)
    return field, field.space.prepare(), interactions


def _add_rate(rates: dict[str, Expression], names: dict[str, Expression], law: object, label: str) -> None:
    """Add a rate law of a state of a field to the rates.

    Its Laplacians become eigenvalues, and an error is raised when it cannot be added.
    """
    targets = law._get_targets() if isinstance(law, RateLaw) else ()
    target = next((name for name, item in names.items() if targets and SR(targets[0]).is_trivially_equal(item)), None)
    if not isinstance(law, RateLaw) or target is None:
        error_msg = f'The dispersion relation takes rate laws of the states of {label}, but got {law!r}.'
        raise AnalysisError(error_msg)
    rates[target] = SR(rates.get(target, 0) + _with_eigenvalue(SR(law.value), EIGENVALUE))


def _linearised_rates(
    field: FieldElement,
    interactions: Sequence[BaseInteraction],
) -> tuple[dict[str, Expression], dict[str, Expression], dict[str, object]]:
    """Return the rate of each state, the state symbols, and the field values.

    The Laplacians of the rates become eigenvalues. The rates add the laws of the interactions bound to the field, which
    read the parameters of the others as `s.<label>.<name>`, as in a run.
    """
    component = field.get_declaring_element()
    states = list(declarations_of(component, VariableKind.STATE))
    values = {name: default_of(component, name) for name in states} | dict(field.values or {})
    parameters = {}
    for name in declarations_of(component, VariableKind.PARAMETER):
        value = np.asarray(values.get(name, default_of(component, name)))
        if value.ndim:
            error_msg = f'The parameter {field.label}.{name} varies over the lattice, so there is no uniform state.'
            raise AnalysisError(error_msg)
        parameters[name] = float(value)
    names = {name: symbol(f'_{name}_') for name in states}
    rates: dict[str, Expression] = {}
    time = symbol('t')
    held = {}
    for interaction in interactions:
        params = interaction._get_law_params()
        held[interaction.label] = {name: params[name] for name in declarations_of(interaction, VariableKind.PARAMETER)}
    for interaction in interactions:
        own = held[interaction.label]
        roles = {
            name: SimpleNamespace(**names, **parameters) for name in declarations_of(interaction, VariableKind.ROLE)
        }
        others = {
            label: SimpleNamespace(**values)
            for label, values in held.items()
            if label != interaction.label and label not in own and label not in roles
        }
        for law in BasePass.get_laws_of(interaction, SimpleNamespace(**others, **roles, **own, t=time)):
            _add_rate(rates, names, law, field.label)
    return {name: rates[name] for name in states if name in rates}, names, values


def _uniform_point(
    rates: dict[str, Expression],
    variables: list[Expression],
    operators: list[Expression],
) -> Callable[[list[float]], list[float]]:
    """Return the function that finds the uniform fixed point of the rates.

    It finds the one nearest a starting point, where every operator is 0.
    """
    local = [rate.subs(dict.fromkeys(operators, 0)) for rate in rates.values()]

    def residual(point: Array) -> list[float]:
        substitution = dict(zip(variables, map(float, point), strict=True))
        return [float(item.subs(substitution)) for item in local]

    return lambda start: [float(item) for item in optimize.fsolve(residual, start)]


def _eigenvalue_terms(entry: Expression, name: str, variables: list[Expression]) -> list[tuple[float, list[int]]]:
    """Return the coefficients and powers of the operator eigenvalues in an entry.

    The entry is one of the linearisation, and the powers follow the order of the variables.
    """
    if not variables:
        try:
            return [(float(entry), [])]
        except (TypeError, ValueError) as error:
            error_msg = f'The linearisation of {name} is not a polynomial in its operators: {entry}.'
            raise AnalysisError(error_msg) from error
    try:
        pairs = [(SR(coefficient), int(power)) for coefficient, power in entry.coefficients(variables[0])]
    except (TypeError, ValueError) as error:
        error_msg = f'The linearisation of {name} is not a polynomial in its operators: {entry}.'
        raise AnalysisError(error_msg) from error
    return [
        (value, [power, *powers])
        for coefficient, power in pairs
        for value, powers in _eigenvalue_terms(coefficient, name, variables[1:])
    ]


def _dispersion_relation(
    system: CompositeSystem,
    at: Mapping[str, float] | None = None,
) -> tuple[Array, Array, Array, Array, dict[str, float]]:
    """Return the wave vectors, lengths, growth rates, frequencies, and uniform state.

    They are those of a field.
    """
    field, lattice, interactions = _single_field(system)
    rates, names, values = _linearised_rates(field, interactions)
    order = list(rates)
    variables = [names[name] for name in order]
    given: dict[str, object] = {**values, **(at or {})}
    start = [float(np.mean(np.asarray(given.get(name, 0.0), dtype=np.float64))) for name in order]
    operators = [EIGENVALUE, *(symbol(DERIVATIVE.format(axis)) for axis in range(len(lattice.shape_)))]
    uniform = start if at is not None else _uniform_point(rates, variables, operators)(start)
    substitution = dict(zip(variables, uniform, strict=True))
    axes = [2 * np.pi * np.fft.fftfreq(n, d=h) for n, h in zip(lattice.shape_, lattice.spacings_, strict=True)]
    waves = np.stack([grid.ravel() for grid in np.meshgrid(*axes, indexing='ij')], axis=1)
    eigenvalues = np.column_stack(
        [_laplacian_eigenvalues(field, lattice, waves), _derivative_eigenvalues(field, lattice, waves)],
    )
    matrices = np.zeros((len(waves), len(order), len(order)), dtype=complex)
    for row, a in enumerate(order):
        for column, b in enumerate(order):
            entry = SR(rates[a].diff(names[b]).subs(substitution)).expand()
            for coefficient, powers in _eigenvalue_terms(entry, f'{field.label}.{a}', operators):
                matrices[:, row, column] += coefficient * np.prod(eigenvalues**powers, axis=1)
    spectra = np.linalg.eigvals(matrices)
    leading = spectra[np.arange(len(waves)), np.argmax(spectra.real, axis=1)]
    magnitudes = np.linalg.norm(waves, axis=1)
    return waves, magnitudes, leading.real, leading.imag, dict(zip(order, uniform, strict=True))
