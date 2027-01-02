"""Test the `_constraint` module of `skcomplex.components.laws`."""

import numpy as np
import pytest
from sage.all__sagemath_symbolics import oo, sin, var
from sage.sets.real_set import RealSet

from skcomplex.components.laws.terms import ConstraintTerm, RateTerm
from skcomplex.components.laws.utils import step, where
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System

from .conftest import PRECISE

POSITIVE = RealSet.open(0, oo)
PENDULUM = {'theta': 0.3, 'm': 2.0, 'g': 9.81, 'l': 1.5}
SPRING = {'x': 1.0, 'm': 2.0, 'k': 3.0}


def _run(label, values, laws, until, dt, *, interactions=()):
    """Return the run of one element whose laws are a function of the namespace of its target."""
    rule = Interaction('laws', laws=laws)
    system = System(components=[Element(label, states=values), rule, *interactions], solver=PRECISE)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def _written(s):
    """Return the pendulum written as Newton's equation."""
    m, g, l, theta = (s.get_value(f'bob.{name}') for name in ('m', 'g', 'l', 'theta'))
    return [ConstraintTerm(m * l * s.get_value('bob.theta', order=2) == -m * g * sin(theta))]


def _solved(s):
    """Return the pendulum written as the rate of its angular velocity."""
    g, l, theta = (s.get_value(f'bob.{name}') for name in ('g', 'l', 'theta'))
    return [RateTerm(s.get_value('bob.theta', order=2), -(g / l) * sin(theta))]


def _get_spring(s):
    """Return the mass, the stiffness, the position, and the acceleration of the mass on a spring."""
    m, k, x = (s.get_value(f'mass.{name}') for name in ('m', 'k', 'x'))
    return m, k, x, s.get_value('mass.x', order=2)


def _driven_equation(s):
    """Return a mass on a spring pushed by a step at time 1, as an equation."""
    m, k, x, acceleration = _get_spring(s)
    return [ConstraintTerm(m * acceleration == -k * x + step(s.get_value('time'), 1))]


def _driven_rate(s):
    """Return a mass on a spring pushed by a step at time 1, as a rate law."""
    m, k, x, acceleration = _get_spring(s)
    return [RateTerm(acceleration, (-k * x + step(s.get_value('time'), 1)) / m)]


def _switched_equation(s):
    """Return a spring that stiffens on the positive side, as an equation."""
    m, k, x, acceleration = _get_spring(s)
    return [ConstraintTerm(m * acceleration == where(x < 0, -k * x, -2 * k * x))]


def _switched_rate(s):
    """Return a spring that stiffens on the positive side, as a rate law."""
    m, k, x, acceleration = _get_spring(s)
    return [RateTerm(acceleration, where(x < 0, -k * x, -2 * k * x) / m)]


def test_equation_takes_two_sides_or_a_relation():
    """Test that an equation takes either a relation or two sides, and splits a relation into its sides."""
    x, h = var('x h')
    law = ConstraintTerm(x == h)
    assert law._get_sides() == (x, h)
    assert ConstraintTerm(1, 2).rhs == 2
    with pytest.raises(ValidationError, match='left and a right side'):
        ConstraintTerm(1)._check()


@pytest.mark.slow
def test_pendulum_as_written_matches_solved_form():
    """Test that `m l theta'' = -m g sin theta` runs exactly like the rate law `theta'' = -(g / l) sin theta`."""
    written = _run('bob', PENDULUM, _written, 5, 0.1)
    solved = _run('bob', PENDULUM, _solved, 5, 0.1)
    assert np.array_equal(written.get_values('bob.theta'), solved.get_values('bob.theta'))


def test_rates_add_to_equation():
    """Test that a rate law on a state with an equation adds to the solved highest derivative."""
    push = Interaction(
        'push',
        laws=lambda s: [RateTerm(s.get_value('bob.theta', order=2), 1.0)],
    )
    trajectory = _run('bob', PENDULUM | {'theta': 0.0}, _written, 0.1, 0.01, interactions=[push])
    assert trajectory.get_values('bob.theta')[-1] == pytest.approx(0.5 * 0.1**2, rel=1e-2)


def test_nonlinear_highest_derivative_is_rejected():
    """Test that an equation with the square of a highest derivative names the equation and the derivative."""
    with pytest.raises(ValidationError, match=r'equation .* of laws is not linear in the highest derivative x_d1'):
        _run('s', {'x': 1.0}, lambda s: [ConstraintTerm(s.get_value('s.x', order=2) ** 2, s.get_value('s.x'))], 1, None)


@pytest.mark.slow
def test_many_equations_are_solved_numerically():
    """Test that seven equations, above the symbolic size, are solved per evaluation with the same result."""
    values = {f'x{index}': 1.0 for index in range(7)}

    def laws(s):
        return [ConstraintTerm(2 * s.get_value(f'o.{name}', order=2), -s.get_value(f'o.{name}')) for name in values]

    trajectory = _run('o', values, laws, 3, 0.1)
    expected = np.cos(trajectory.times / np.sqrt(2))
    for index in range(7):
        assert np.allclose(trajectory.get_values(f'o.x{index}'), expected, atol=1e-7)


@pytest.mark.parametrize(
    ('equation', 'rate'),
    [(_driven_equation, _driven_rate), (_switched_equation, _switched_rate)],
    ids=['driver', 'condition'],
)
def test_equation_with_driver_or_condition_matches_rate(equation, rate):
    """Test that equations with a driver or a condition on the right side run like their rate laws."""
    first = _run('mass', SPRING, equation, 3, 0.1)
    second = _run('mass', SPRING, rate, 3, 0.1)
    assert first.get_values('mass.x') == pytest.approx(second.get_values('mass.x'), abs=1e-8)


def test_check_names_equations_as_symbolic_only():
    """Test that a function as a side of an equation raises an error pointing to a rate law."""
    with pytest.raises(ValidationError, match=r'solved symbolically.*`rate` of a `DynamicLaw`'):
        ConstraintTerm(var('x'), print)._check()
