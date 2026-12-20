"""Test the `_invariants` module of `skcomplex.core.analysis`."""

from types import SimpleNamespace

import pytest
from sage.all__sagemath_symbolics import SR, Expression, sqrt

from skcomplex.core.analysis import invariants
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, ConstraintLaw, RateLaw
from skcomplex.core.errors import AnalysisError
from skcomplex.core.systems import System
from skcomplex.core.types import Observable

from ...conftest import _lorenz

MU = 0.01215


def _distances(x, y):
    """Return the distances of a point from the two primaries."""
    return sqrt((x + MU) ** 2 + y**2), sqrt((x - 1 + MU) ** 2 + y**2)


def _pulls(x: Expression, y: Expression) -> tuple[Expression, Expression]:
    """Return the pulls of the two primaries and the centrifugal force on a point, along `x` and along `y`."""
    first, second = _distances(x, y)
    pull_x = x - (1 - MU) * (x + MU) / first**3 - MU * (x - 1 + MU) / second**3
    pull_y = y - (1 - MU) * y / first**3 - MU * y / second**3
    return pull_x, pull_y


def _rotating_motion(s: SimpleNamespace) -> list[BaseLaw]:
    """Return the Euler-Lagrange equations of the light body in the rotating frame, with their Coriolis terms."""
    x, y, t = s.target.x, s.target.y, s.t
    pull_x, pull_y = _pulls(x, y)
    return [
        ConstraintLaw(x.diff(t, 2) - 2 * y.diff(t) == pull_x, target=x),
        ConstraintLaw(y.diff(t, 2) + 2 * x.diff(t) == pull_y, target=y),
    ]


def _kepler_motion(s: SimpleNamespace) -> list[BaseLaw]:
    """Return the Hamilton equations of a planet around a star at the origin."""
    planet = s.target
    pull = -s.G * s.mass / sqrt(planet.x**2 + planet.y**2) ** 3
    return [
        RateLaw(planet.x, planet.px),
        RateLaw(planet.y, planet.py),
        RateLaw(planet.px, pull * planet.x),
        RateLaw(planet.py, pull * planet.y),
    ]


def _two_body_orbit() -> System:
    """Return a light planet on a circular orbit around a heavy star, the Kepler problem of their separation."""
    planet = Element('planet', values={'x': 10.0, 'y': 0.0, 'px': 0.0, 'py': 10.0})
    gravity = Interaction('gravity', roles={'target': 'planet'}, params={'G': 1.0, 'mass': 1000.0}, laws=_kepler_motion)
    return System(elements=[planet], interactions=[gravity])


def _jacobi(s):
    """Return the Jacobi constant of the light body."""
    body = s.body
    first, second = _distances(body.x, body.y)
    return body.x**2 + body.y**2 + 2 * (1 - MU) / first + 2 * MU / second - body.x_d1**2 - body.y_d1**2


def _lagrangian_three_body() -> System:
    """Return the restricted three-body problem written with the Euler-Lagrange equations of the rotating frame."""
    motion = Interaction('motion', roles={'target': 'body'}, laws=_rotating_motion)
    body = Element('body', values={'x': 0.5, 'y': 0.0})
    return System(elements=[body], interactions=[motion])


def _kepler_expressions() -> list[Observable]:
    """Return the energy, the angular momentum, and the first momentum of the Kepler problem."""
    return [
        Observable(
            'energy',
            lambda s: (s.planet.px**2 + s.planet.py**2) / 2
            - s.gravity.G
            * s.gravity.mass
            / sqrt(
                s.planet.x**2 + s.planet.y**2,
            ),
        ),
        Observable('angular_momentum', lambda s: s.planet.x * s.planet.py - s.planet.y * s.planet.px),
        Observable('px', lambda s: s.planet.px),
    ]


@pytest.mark.slow
def test_run_reports_the_energy_and_angular_momentum_of_kepler_conserved():
    """Test that the energy and angular momentum of the Kepler problem are conserved and a momentum is not."""
    system = _two_body_orbit()
    analysis = invariants(system, expressions=_kepler_expressions())
    planet = analysis.namespace.planet
    assert analysis.derivatives[planet.x] == planet.px
    assert analysis.conserved == {'energy': True, 'angular_momentum': True, 'px': False}
    assert analysis.methods['energy'] == 'symbolic'
    gravity = analysis.namespace.gravity
    expected = -gravity.G * gravity.mass * planet.x / (planet.x**2 + planet.y**2) ** SR(3 / 2)
    assert bool((analysis.rates['px'] - expected).simplify_full() == 0)


@pytest.mark.slow
def test_run_reports_the_jacobi_integral_of_a_lagrangian_system_conserved():
    """Test that the Jacobi integral of the Euler-Lagrange restricted three-body problem has a zero Lie derivative."""
    expressions = [Observable('jacobi', _jacobi), Observable('x', lambda s: s.body.x)]
    analysis = invariants(_lagrangian_three_body(), expressions=expressions, random_state=0)
    assert analysis.conserved == {'jacobi': True, 'x': False}


def test_run_rejects_an_expression_of_no_system():
    """Test that an expression that is not an observable of the system raises an error."""
    with pytest.raises(AnalysisError, match='not an expression of the system'):
        invariants(_lorenz(), expressions=['x'])


def _swing(s):
    """Return the rate laws of a unit spring in the position and the momentum."""
    return [RateLaw(s.target.q, s.target.p), RateLaw(s.target.p, -s.target.q)]


def test_run_reports_the_energy_of_a_one_off_spring_conserved_and_its_position_moving():
    """Test that a spring written as a one-off interaction conserves its energy and moves its position at rate p."""
    spring = Interaction('spring', roles={'target': 'mass'}, laws=_swing)
    system = System(elements=[Element('mass', values={'q': 1.0, 'p': 0.0})], interactions=[spring])
    expressions = [
        Observable('energy', lambda s: s.mass.q**2 + s.mass.p**2),
        Observable('position', lambda s: s.mass.q),
    ]
    result = invariants(system, expressions=expressions)
    assert result.conserved == {'energy': True, 'position': False}
    assert str(result.rates['position']) == 'p_mass'
