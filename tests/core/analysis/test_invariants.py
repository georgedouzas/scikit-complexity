"""Test the `_invariants` module of `skcomplex.core.analysis`."""

import pytest
from sage.all__sagemath_symbolics import SR, sqrt

from skcomplex.core.analysis import invariants
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.errors import AnalysisError
from skcomplex.core.systems import System
from skcomplex.core.types import Observable
from skcomplex.systems.general.mechanics import EulerLagrangeInteraction
from skcomplex.systems.physics.celestial_mechanics import TwoBodyOrbitSystem
from skcomplex.systems.physics.nonlinear_oscillators import HenonHeilesSystem

MU = 0.01215


def _distances(x, y):
    """Return the distances of a point from the two primaries."""
    return sqrt((x + MU) ** 2 + y**2), sqrt((x - 1 + MU) ** 2 + y**2)


def _rotating_lagrangian(s):
    """Return the Lagrangian of the rotating frame."""
    body = s.target
    vx, vy = body.x.diff(s.t), body.y.diff(s.t)
    first, second = _distances(body.x, body.y)
    kinetic = (vx**2 + vy**2) / 2 + body.x * vy - body.y * vx + (body.x**2 + body.y**2) / 2
    return kinetic + (1 - MU) / first + MU / second


def _jacobi(s):
    """Return the Jacobi constant of the light body."""
    body = s.body
    first, second = _distances(body.x, body.y)
    return body.x**2 + body.y**2 + 2 * (1 - MU) / first + 2 * MU / second - body.x_d1**2 - body.y_d1**2


def _lagrangian_three_body() -> System:
    """Return the restricted three-body problem written with an Euler-Lagrange interaction."""
    motion = EulerLagrangeInteraction('motion', target='body', states=('x', 'y'), lagrangian=_rotating_lagrangian)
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
    system = TwoBodyOrbitSystem().prepare().system_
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
        invariants(HenonHeilesSystem().prepare().system_, expressions=['x'])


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
