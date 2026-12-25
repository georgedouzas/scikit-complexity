"""Test the solver of Caputo fractional differential equations."""

import dataclasses
import math

import numpy as np
import pytest

from skcomplex import SystemTags, Tags, check_compatible
from skcomplex.analysis._symbolic import _MittagLefflerFunction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import fractional
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import CoSimulationSolver, FractionalSolver, RungeKuttaSolver
from skcomplex.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.enums import FormKind
from skcomplex.errors import SolverError, TagError, ValidationError
from skcomplex.systems import System
from skcomplex.types import Step

from ...conftest import _horizon

SCHEMES = ['grunwald-letnikov', 'l1', 'abm']


def _relaxation(s, alpha):
    """Return the relaxation `-x` of the value `x` of the target, with a Caputo derivative of an order below 1."""
    x = s.target.x
    return DynamicLaw(target=fractional(x, alpha) if alpha < 1 else x.diff(s.t), rate=-x)


def _relaxing(label: str = 'a') -> System:
    """Return a value that relaxes with a Caputo derivative of order 0.6."""
    relax = Interaction('relax', roles={'target': 'a'}, laws=lambda s: [_relaxation(s, 0.6)])
    return System(label, elements=[Element('a', values={'x': 1.0})], interactions=[relax])


def _decaying() -> System:
    """Return a value that decays exponentially."""
    decay = Interaction('decay', roles={'target': 'a'}, laws=lambda s: [_relaxation(s, 1)])
    return System(elements=[Element('a', values={'x': 1.0})], interactions=[decay])


def _mixed() -> System:
    """Return a fractional value of order 0.5 and an ordinary value that both relax."""
    relax = Interaction(
        'relax',
        roles={'target': 'a'},
        laws=lambda s: [_relaxation(s, 0.5), DynamicLaw(target=s.target.y.diff(s.t), rate=-s.target.y)],
    )
    return System(elements=[Element('a', values={'x': 1.0, 'y': 1.0})], interactions=[relax])


def _counter(label: str) -> System:
    """Return a value that counts the steps of a discrete map."""
    count = Interaction(
        'count',
        roles={'target': 'c'},
        laws=lambda s: [DynamicLaw(target=s.target.k, update=s.target.k + 1)],
    )
    return System(label, elements=[Element('c', values={'k': 0.0})], interactions=[count])


def _advance(stepper, problem, until, frames=1):
    """Return the state of a problem after advancing a stepper to a time in equal frames."""
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    x, t = problem.initial_state, 0.0
    for index in range(frames):
        following = until * (index + 1) / frames
        x = stepper.apply(Step(t, x, problem.initial_parameters, following)).state_
        t = following
    return x


def test_compiler_rate_law_on_fractional_state_gives_fractional_form():
    """Test that a rate law on a state of order 0.6 compiles to the fractional form with the order of every state."""
    problem = _mixed().prepare()._problem
    assert problem.form == FormKind.FRACTIONAL
    assert problem.orders.tolist() == [0.5, 1.0]
    assert problem.drift(0.0, problem.initial_state, problem.initial_parameters).tolist() == [-1.0, -1.0]


def test_compiler_order_one_gives_ode_form():
    """Test that a state of order 1 compiles to the ODE form without orders."""
    problem = _decaying().prepare()._problem
    assert problem.form == FormKind.ODE
    assert problem.orders.size == 0


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend], ids=['numpy', 'numba'])
def test_scheme_converges_to_mittag_leffler_relaxation(scheme, backend):
    """Test that a scheme matches E_0.6(-t^0.6) at time 5, with a smaller error for the smaller step."""
    problem = _relaxing().set_params(backend=backend()).prepare()._problem
    exact = float(_MittagLefflerFunction._get_mittag_leffler(0.6, 1.0, -(5.0**0.6)))
    errors = [abs(_advance(FractionalSolver(scheme, dt=dt), problem, 5.0)[0] - exact) for dt in (0.01, 0.005)]
    assert errors[0] < 1e-3
    assert errors[1] < errors[0]


@pytest.mark.parametrize('scheme', ['grunwald-letnikov', 'l1'])
def test_scheme_short_memory_matches_full_memory(scheme):
    """Test that a memory window of 10 time units stays within 1e-3 of the whole history at time 20."""
    problem = _relaxing().prepare()._problem
    full = _advance(FractionalSolver(scheme, dt=0.01), problem, 20.0)
    short = _advance(FractionalSolver(scheme, dt=0.01, method_params={'memory': 10.0}), problem, 20.0, frames=20)
    assert abs(short[0] - full[0]) < 1e-3


@pytest.mark.parametrize('scheme', SCHEMES)
def test_scheme_of_order_one_matches_exponential_decay(scheme):
    """Test that a scheme on a state of order 1 follows the exponential decay."""
    problem = _decaying().prepare()._problem
    assert _advance(FractionalSolver(scheme, dt=0.001), problem, 1.0)[0] == pytest.approx(math.exp(-1.0), abs=1e-3)


@pytest.mark.parametrize('scheme', SCHEMES)
def test_scheme_frames_continue_the_history(scheme):
    """Test that advancing in several frames gives the run of one frame, with ordinary states along."""
    problem = _mixed().prepare()._problem
    whole = _advance(FractionalSolver(scheme, dt=0.01), problem, 2.0)
    framed = _advance(FractionalSolver(scheme, dt=0.01), problem, 2.0, frames=8)
    assert framed == pytest.approx(whole, abs=1e-12)
    assert framed[1] == pytest.approx(math.exp(-2.0), abs=1e-2)


def test_scheme_restarts_after_a_change_of_a_fractional_state():
    """Test that a change of a fractional state between frames starts a new history from the changed state."""
    problem = _relaxing().prepare()._problem
    stepper = FractionalSolver(method='grunwald-letnikov', dt=0.01)
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    p = problem.initial_parameters
    stepper.apply(Step(0.0, problem.initial_state, p, 1.0))
    restarted = stepper.apply(Step(1.0, np.array([1.0]), p, 2.0)).state_
    fresh = _advance(FractionalSolver(method='grunwald-letnikov', dt=0.01), problem, 1.0)
    assert restarted == pytest.approx(fresh, abs=1e-12)


def test_scheme_rejects_times_off_the_grid():
    """Test that a frame that does not fall on the grid of the run is rejected."""
    problem = _relaxing().prepare()._problem
    stepper = FractionalSolver(method='l1', dt=0.1)
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    with pytest.raises(SolverError, match='multiple of dt'):
        stepper.apply(Step(0.0, problem.initial_state, problem.initial_parameters, 0.25))


@pytest.mark.parametrize(
    ('stepper', 'match'),
    [
        (FractionalSolver(method='l1', dt=0.0), 'dt of FractionalSolver'),
        (FractionalSolver(method='l1', method_params={'memory': -1.0}), 'memory'),
    ],
)
def test_scheme_rejects_invalid_settings(stepper, match):
    """Test that a step or a memory window that is not positive is rejected when the solver is prepared."""
    problem = _relaxing().prepare()._problem
    with pytest.raises(ValidationError, match=match):
        stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))


def test_ordinary_stepper_rejects_fractional_form():
    """Test that an ODE stepper rejects a problem of the fractional form."""
    problem = _relaxing().prepare()._problem
    with pytest.raises(TagError, match='fractional differential equations'):
        check_compatible(RungeKuttaSolver(), Tags('system', system_tags=SystemTags(form=problem.form)))


def test_simulation_runs_fractional_system_with_default_solver():
    """Test that a simulation runs a fractional system with the fractional predictor-corrector by default."""
    trajectory = _relaxing().prepare().simulate(horizon=_horizon(5, 0.5))
    assert DEFAULT_SOLVERS[trajectory.problem.form] is FractionalSolver
    exact = float(_MittagLefflerFunction._get_mittag_leffler(0.6, 1.0, -(5.0**0.6)))
    assert trajectory.get_values('a.x')[-1] == pytest.approx(exact, abs=1e-4)


def test_cosimulation_runs_fractional_partition():
    """Test that a fractional subsystem runs as a partition of the fractional form next to a discrete map."""
    system = System(systems=[_relaxing('memory'), _counter('steps')], solver=CoSimulationSolver())
    trajectory = system.prepare().simulate(horizon=np.arange(6.0))
    forms = {partition.name: partition.problem.form for partition in trajectory.problem.partitions}
    assert forms == {'memory': FormKind.FRACTIONAL, 'steps': FormKind.DISCRETE}
    exact = float(_MittagLefflerFunction._get_mittag_leffler(0.6, 1.0, -(5.0**0.6)))
    assert trajectory.get_values('memory/a.x')[-1] == pytest.approx(exact, abs=1e-4)
    assert trajectory.get_values('steps/c.k')[-1] == 5
