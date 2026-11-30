"""Test the `Solver` class."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, NoiseLaw, ObjectiveLaw, RateLaw
from skcomplex.core.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.core.engine.problems._steps import step_count
from skcomplex.core.engine.solvers import (
    GillespieSolver,
    GradientFlowSolver,
    IterationSolver,
    MetropolisSolver,
    MinimizeSolver,
    RungeKuttaSolver,
    SDESolver,
    Solver,
    Step,
    SymplecticSolver,
)
from skcomplex.core.errors import TagError
from skcomplex.core.systems import System
from skcomplex.core.types import Role
from skcomplex.systems.biology.common.populations import ExponentialGrowthInteraction, PopulationElement
from skcomplex.systems.economics.markets import CobwebInteraction, MarketElement


def _growth_problem():
    """Return the compiled problem of exponential growth."""
    system = System(
        elements=[PopulationElement('a', x=1)],
        interactions=[ExponentialGrowthInteraction('g', target='a', r=1.0)],
    )
    return system.prepare()._problem


def test_stepper_wrong_form_raises_error():
    """Test that a stepper refuses a problem of another form."""
    with pytest.raises(TagError, match='GillespieSolver does not fit the form ordinary differential equations'):
        GillespieSolver().prepare(dataclasses.replace(_growth_problem(), random_state=0))


@pytest.mark.parametrize(
    ('t', 'until', 'dt', 'count'),
    [(0.1, 0.4, 0.1, 3), (0.0, 1.0, 0.3, 4), (0.0, 1e-20, 0.1, 1), (0.0, 1.0, 1.0, 1), (0.0, 1.0 + 1e-12, 0.1, 10)],
)
def test_step_count_rounds_up_beyond_rounding(t, until, dt, count):
    """Test that the step count rounds up, takes at least one step, and ignores a span just above whole steps."""
    assert step_count(t, until, dt) == count


def _bead_laws(s):
    """Return the laws of the beads, `x' = v` and `v' = -x^3`."""
    x, v = s.target.x, s.target.v
    return [RateLaw(x.diff(s.t), v), RateLaw(v.diff(s.t), -(x**3))]


def _walker_laws(s):
    """Return the laws of the walkers, a cubic drift and a multiplicative noise."""
    x = s.target.x
    return [RateLaw(x.diff(s.t), -(x**3)), NoiseLaw(x, 0.5 * x)]


def _system(kind, backend):
    """Return a nonlinear system of the oscillator, noise, or map kind on a backend."""
    start = [1.0, 0.5, -0.2]
    if kind == 'ode':
        beads = Element('beads', values={'x': start, 'v': [0.0, 0.0, 0.0]}, size=3)
        motion = Interaction('motion', roles={'target': 'beads'}, laws=_bead_laws)
        return System(elements=[beads], interactions=[motion], backend=backend)
    if kind == 'sde':
        walkers = Element('walkers', values={'x': start}, size=3)
        motion = Interaction('motion', roles={'target': 'walkers'}, laws=_walker_laws)
        return System(elements=[walkers], interactions=[motion], backend=backend)
    return System(
        elements=[MarketElement('m', price=1.0)],
        interactions=[CobwebInteraction('c', target='m', a=10, b=2, c=1, d=1)],
        backend=backend,
    )


@pytest.mark.parametrize(
    ('stepper', 'kind'),
    [
        (RungeKuttaSolver(dt=0.1), 'ode'),
        (SymplecticSolver(dt=0.1), 'ode'),
        (SDESolver(dt=0.1), 'sde'),
        (SDESolver(method='milstein', dt=0.1), 'sde'),
        (SDESolver(method='heun', dt=0.1), 'sde'),
        (IterationSolver(), 'map'),
    ],
)
def test_fixed_step_steppers_agree_on_both_backends(stepper, kind):
    """Test that every fixed-step stepper takes the same steps and draws on the NumPy and Numba backends."""
    states, generators = [], []
    for backend in (NumpyBackend(), NumbaBackend()):
        problem = _system(kind, backend).prepare()._problem
        rng = np.random.default_rng(0)
        stepper.prepare(dataclasses.replace(problem, random_state=rng))
        states.append(stepper.apply(Step(0.1, problem.initial_state, problem.initial_parameters, 3.4)).state_)
        generators.append(rng.bit_generator.state)
    np.testing.assert_allclose(states[0], states[1], rtol=1e-12)
    assert generators[0] == generators[1]


class Well(Interaction):
    """Interaction whose objective is a quadratic well around a centre."""

    def __init__(self, label: str, *, target: Role = 'ball', centre: float = 2.0) -> None:
        super().__init__(label)
        self.target = target
        self.centre = centre

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the well as the objective."""
        super()._prepare(context)
        x = context.target.x
        self.laws_: list[BaseLaw] = [ObjectiveLaw((x - context.centre) ** 2, x)]


@pytest.mark.parametrize('solver', [MinimizeSolver, GradientFlowSolver, MetropolisSolver])
def test_objective_solvers_read_the_objective_and_its_gradient(solver):
    """Test that every objective solver gives the value and the gradient of the objective at a state."""
    assert issubclass(solver, Solver)
    system = System(elements=[Element('ball', values={'x': 0.0})], interactions=[Well('well')], solver=solver())
    prepared = system.prepare().solver_
    prepared.prepare(system._problem)
    value, gradient = prepared._get_objective_function(system._problem)(
        np.array([0.0]),
        system._problem.initial_parameters,
    )
    assert (value, gradient.tolist()) == (pytest.approx(4.0), [pytest.approx(-4.0)])
