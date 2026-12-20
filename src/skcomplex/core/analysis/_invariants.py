"""Derive the conserved quantities of a system with Sage."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.problems import CompositeSystem
from ..errors import AnalysisError
from ..systems import System
from ..types import Observable, check_random_state
from ._base import _get_system, _read_system, _validate_source
from ._expressions import express
from ._stability import _Dynamics
from .types import DataSource

TOLERANCE = 1e-9


@dataclass(frozen=True)
class InvariantsResult:
    """A result of `invariants`, the rates of expressions and if they are conserved.

    It holds the symbols of the system, its first-order equations, and for every expression its rate of change,
    whether it is conserved, and the method that decided, such as the energy `x² + x'²` of a unit spring with a rate of
    0. It reports the conserved energy of a pendulum, the conserved total of an epidemic, and the conserved money of an
    exchange economy.

    Read more in the user guide, under Analyse.

    Args:
        namespace:
            The namespace of the symbols of the states and parameters of the system, where `s.<element>.<state>` is
            the symbol of a state and `s.t` the time.

        derivatives:
            A mapping from the symbol of every state component to its first-order derivative, the right side of the
            equations of the system.

        parameters:
            A mapping from the symbol of every parameter to its value.

        rates:
            A mapping from every label to the rate of change of its expression.

        conserved:
            A mapping from every label to whether its expression is conserved.

        methods:
            A mapping from every label to the method that decided, `'symbolic'` or `'numeric'`.

    See Also:
        invariants: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import invariants
        >>> from skcomplex.core.types import Observable
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> position = Observable('position', lambda s: s.mass.x)
        >>> invariants(system, expressions=[position]).rates['position']
        x_d1_mass
    """

    namespace: SimpleNamespace
    derivatives: dict[Expression, Expression]
    parameters: dict[Expression, float]
    rates: dict[str, Expression]
    conserved: dict[str, bool]
    methods: dict[str, str]


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('system')))
def invariants(
    source: DataSource,
    *,
    expressions: Sequence[Observable] = (),
    n_samples: int = 16,
    random_state: int | np.random.Generator | None = None,
) -> InvariantsResult:
    """Return the rates of expressions of a system and whether they are conserved.

    The rate `df/dt` of an expression `f` is its derivative along the equations of the system, `diff(f, t) + sum df/dx
    x'`. An expression is conserved when its rate simplifies to zero, or, when simplification does not decide, when the
    rate is zero within a tolerance at random states with the parameters at their values, such as the energy `x² + x'²`
    of a unit spring. The expressions are `Observable`s whose expression is a function of the namespace of the
    system, where `s.<element>.<state>` is the symbol of a state. It finds the conserved energy of a pendulum, the
    conserved total of an epidemic, and the conserved money of an exchange economy.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The system, or a trajectory of it.

        expressions:
            The expressions to check.

        n_samples:
            The number of random states of the numeric check.

        random_state:
            The seed or generator of the random states.

    Returns:
        result:
            The rates of the expressions and whether they are conserved.

    Raises:
        AnalysisError:
            The source is not a system, the system is not an ODE, or an expression or the number of samples is
            invalid.

    See Also:
        stability: Finds the fixed points of a system and whether they are stable.
        symbolic: Derives the equations of a system as symbolic expressions.
        express: Returns an observable or a path of a system in the symbols of its states.

    Examples:
        >>> from skcomplex.core.analysis import invariants
        >>> from skcomplex.core.types import Observable
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> energy = Observable('energy', lambda s: s.mass.x**2 + s.mass.x_d1**2)
        >>> invariants(system, expressions=[energy]).conserved
        {'energy': True}
    """
    _validate_source(invariants, source)
    _check_inputs(expressions, n_samples)
    system = _get_system(source)
    declared = _read_system(system)
    if not isinstance(system, System) or not isinstance(declared, CompositeSystem):
        error_msg = (
            f'Invariants are derived from the interactions of a system, not from {type(declared).__name__}. Give the '
            'system.'
        )
        raise AnalysisError(error_msg)
    dynamics = _Dynamics._get_dynamics_of(declared)
    namespace = dynamics.problem.get_namespace()
    rng = check_random_state(random_state)
    rates, conserved, methods = {}, {}, {}
    for expression in expressions:
        value = express(namespace, expression)
        terms = [value.diff(SR(dynamics.problem.time))]
        terms += [value.diff(item) * rate for item, rate in zip(dynamics.symbols, dynamics.rates, strict=True)]
        rate, is_conserved, method = _decide(dynamics, terms, rng, n_samples)
        rates[expression.label] = rate
        conserved[expression.label], methods[expression.label] = is_conserved, method
    derivatives = dict(zip(dynamics.symbols, dynamics.rates, strict=True))
    return InvariantsResult(namespace, derivatives, dict(dynamics.parameters), rates, conserved, methods)


def _check_inputs(expressions: Sequence[Observable], n_samples: int) -> None:
    """Raise an error for a foreign expression or a number of samples below one."""
    for expression in expressions:
        if not isinstance(expression, Observable) or expression.group is not None:
            error_msg = f'{expression!r} is not an expression of the system. Give an Observable without group.'
            raise AnalysisError(error_msg)
    if not isinstance(n_samples, int) or n_samples < 1:
        error_msg = f'invariants has n_samples={n_samples!r}. Use a positive integer.'
        raise AnalysisError(error_msg)


def _vanishes(dynamics: _Dynamics, terms: list[Expression], rng: np.random.Generator, samples: int) -> bool:
    """Check whether a sum of terms vanishes.

    It vanishes relative to the size of its terms at random states.
    """
    found = False
    for _ in range(samples):
        draws = rng.uniform(-1, 1, len(dynamics.symbols))
        point = {item: SR(float(value)) for item, value in zip(dynamics.symbols, draws, strict=True)}
        point |= {**dynamics.parameters, SR(dynamics.problem.time): SR(float(rng.uniform()))}
        values = np.array([complex(SR(term).subs(point)) for term in terms])
        if not np.isfinite(values).all():
            continue
        if abs(values.sum()) > TOLERANCE * max(1.0, float(np.abs(values).sum())):
            return False
        found = True
    return found


def _decide(
    dynamics: _Dynamics,
    terms: list[Expression],
    rng: np.random.Generator,
    samples: int,
) -> tuple[Expression, bool, str]:
    """Return the simplified sum of terms, whether it is zero, and the deciding method."""
    total = sum(terms, SR(0)).simplify_full()
    if total.is_zero():
        return total, True, 'symbolic'
    if total.is_numeric():
        return total, False, 'symbolic'
    return total, _vanishes(dynamics, terms, rng, samples), 'numeric'
