"""Test the explicit Runge-Kutta solver."""

import dataclasses
import math
import warnings
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import Expression, cos, oo, sin
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import divergence, laplacian, sign, step
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import (
    BaseSolver,
    RungeKuttaSolver,
    Solver,
)
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System

from ...conftest import _horizon

HANG_TIMEOUT = 300


def _swing_up_control(s: SimpleNamespace) -> Expression:
    """Return the bang-bang control `-mu sign(theta' cos theta) sign(omega^2 - E)` of the energy of a pendulum."""
    theta = s.get_value('pendulum.theta')
    energy = s.get_value('pendulum.theta', order=1) ** 2 / 2 - s.get_value('omega') ** 2 * cos(theta)
    return (
        -s.get_value('mu')
        * sign(s.get_value('pendulum.theta', order=1) * cos(theta))
        * sign(s.get_value('omega') ** 2 - energy)
    )


def _swing_up_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the pendulum `theta'' = -omega^2 sin theta - u cos theta` and its pivot `f'' = u` under the control."""
    theta, f, control = s.get_value('pendulum.theta'), s.get_value('pendulum.f'), _swing_up_control(s)
    return [
        DynamicLaw(
            target=theta.diff(s.get_value('time'), 2),
            rate=-(s.get_value('omega') ** 2) * sin(theta) - control * cos(theta),
        ),
        DynamicLaw(target=f.diff(s.get_value('time'), 2), rate=control),
    ]


def _swing_up(solver: BaseSolver) -> System:
    """Return a pendulum whose pivot a bang-bang control of its energy swings up to the inverted position."""
    pendulum = Element('pendulum', states={'theta': 0.0, "theta'": 0.5, 'f': 0.0, "f'": 0.0})
    equations = Interaction(
        'equations',
        constants={'omega': 1.5652475842498528, 'mu': 0.1},
        laws=_swing_up_laws,
    )
    return System(components=[pendulum, equations], solver=solver)


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount."""

    def __init__(self, label: str, *, x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0) -> None:
        super().__init__(label)
        self.x = x


def _rate_system(rate, x: float = 0.0, dt: float = 0.5) -> System:
    """Return a tank whose amount changes at a rate, a function of the namespace, run by Euler steps of `dt`."""
    interaction = Interaction(
        'rate',
        laws=lambda s: [DynamicLaw(target=s.get_value('tank.x', order=1), rate=rate(s))],
    )
    return System(
        components=[AmountElement('tank', x=x), interaction],
        solver=RungeKuttaSolver(method='euler', dt=dt),
    )


def _relaxing_system() -> System:
    """Return a state that relaxes towards a goal."""
    return _rate_system(lambda s: (10.0 - s.get_value('tank.x')) / 2.0)


def test_run_takes_explicit_steps():
    """Test that every step of a run is the state plus the step times the rate at the start of the step."""
    trajectory = _relaxing_system().prepare().simulate(horizon=_horizon(3, 0.5))
    expected = [0.0]
    for _ in range(6):
        expected.append(expected[-1] + 0.5 * (10.0 - expected[-1]) / 2.0)
    assert np.allclose(trajectory.get_values('tank.x'), expected)


def test_run_splits_a_frame_into_steps():
    """Test that a frame longer than the step takes several steps."""
    system = _relaxing_system().prepare()
    frames = system.simulate(horizon=np.arange(4.0))
    steps = system.simulate(horizon=_horizon(3, 0.5))
    assert np.allclose(frames.get_values('tank.x'), steps.get_values('tank.x')[::2])


def test_run_rejects_a_step_that_is_not_positive():
    """Test that a step that is not positive raises an error when the solver is prepared."""
    problem = _relaxing_system().prepare()._problem
    with pytest.raises(ValidationError, match=r'dt of RungeKuttaSolver is 0\.0'):
        RungeKuttaSolver(method='euler', dt=0.0).prepare(dataclasses.replace(problem, random_state=0))


def _delayed_rate(s):
    """Return the value of the state one time unit ago."""
    return s.get_value('tank.x')(t=s.get_value('time') - 1.0)


def _stepped_rate(s):
    """Return a rate that rises at a time."""
    return step(s.get_value('time'), 1.0, 2.0)


def test_run_reads_delays_from_the_steps_of_the_run():
    """Test that a delayed value reads the state of the step that the delay names, the first state before the start."""
    trajectory = _rate_system(_delayed_rate, x=1.0, dt=0.25).prepare().simulate(horizon=_horizon(2, 0.25))
    expected = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5625, 2.9375, 3.375]
    assert np.allclose(trajectory.get_values('tank.x'), expected)


def test_run_steps_over_a_signal():
    """Test that a signal of time takes its new value at the step that starts at its time."""
    trajectory = _rate_system(_stepped_rate, dt=0.25).prepare().simulate(horizon=_horizon(2, 0.25))
    assert np.allclose(trajectory.get_values('tank.x'), [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0])


@pytest.mark.slow
@pytest.mark.timeout(HANG_TIMEOUT)
def test_fixed_step_integrators_step_over_switches_of_the_drift():
    """Test that RK4 steps over the swing-up controller switch instead of firing its hidden event forever."""
    system = _swing_up(RungeKuttaSolver(dt=0.01))
    assert any(event.hidden for event in PassCompiler().prepare(system.prepare()).apply().problem_.events)
    trajectory = system.prepare().simulate(horizon=_horizon(75, 0.1))
    assert trajectory.times[-1] == pytest.approx(75)


def test_ode_solvers_derive_from_the_solver_base():
    """Test that the solvers of the compiler's problem derive from the solver base through the engine's solver."""
    assert issubclass(RungeKuttaSolver, Solver)
    assert issubclass(RungeKuttaSolver, BaseSolver)


def _shock_laws(s):
    """Return the Burgers flux of the line."""
    u = s.get_value('line.u')
    return [DynamicLaw(target=s.get_value('line.u', order=1), rate=-divergence([u**2 / 2]))]


def _viscous_burgers_laws(s):
    """Return the Burgers flux and its viscous Laplacian."""
    u = s.get_value('line.u')
    return [
        *_shock_laws(s),
        DynamicLaw(target=s.get_value('line.u', order=1), rate=s.get_value('line.nu') * laplacian(u)),
    ]


@pytest.mark.parametrize('riemann', ['rusanov', pytest.param('godunov', marks=pytest.mark.slow)])
def test_numerical_fluxes_conserve(riemann):
    """Test that the Rusanov and Godunov fluxes conserve the total of a shock without overshoots."""
    initial = 1.5 + np.sin((np.arange(100) + 0.5) * 2 * math.pi / 100)
    space = LatticeSpace(
        100,
        spacing=2 * math.pi / 100,
        discretization='finite-volume',
        scheme=riemann,
    )
    line = Element('line', states={'u': initial}, space=space)
    flux = Interaction('flux', laws=_shock_laws)
    system = System(components=[line, flux], solver=RungeKuttaSolver(method='ssprk', dt=0.01)).prepare()
    values = system.simulate(horizon=_horizon(2, 2)).states[-1]
    assert values.sum() == pytest.approx(initial.sum(), rel=1e-12)
    assert initial.min() - 1e-12 <= values.min() <= values.max() <= initial.max() + 1e-12


@pytest.mark.slow
def test_viscous_burgers_respects_diffusive_limit():
    """Test that SSPRK keeps viscous Burgers within its initial range with no stability warning."""
    n = 200
    spacing = 2 * math.pi / n
    initial = 1.5 + np.sin((np.arange(n) + 0.5) * spacing)
    space = LatticeSpace(n, spacing=spacing, discretization='finite-volume')
    line = Element('line', states={'u': initial}, constants={'nu': 0.5}, space=space)
    flux = Interaction('flux', laws=_viscous_burgers_laws)
    system = System(components=[line, flux], solver=RungeKuttaSolver(method='ssprk', dt=0.01)).prepare()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        values = system.simulate(horizon=_horizon(0.5, 0.05)).get_values('line.u')
    assert values.min() >= initial.min() - 1e-12
    assert values.max() <= initial.max() + 1e-12
