"""Test the solver that samples linear stochastic differential equations exactly."""

import numpy as np
import pytest
import scipy.linalg
from sage.all__sagemath_symbolics import sin

from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import ExactLinearSDESolver, SDESolver
from skcomplex.errors import SolverError, TagError
from skcomplex.systems import Element, Interaction, System

from ...conftest import _horizon

ROTATION = np.array([[-1.0, -2.0], [2.0, -1.0]])


def _system(laws, solver=None, n_members=None, **values):
    """Return one element `o` of values whose interaction `laws` sets the laws, with the exact solver."""
    interaction = Interaction('laws', laws=laws)
    return System(
        components=[Element('o', states=values, constants={'n_members': n_members}), interaction],
        solver=ExactLinearSDESolver() if solver is None else solver,
    )


def _ornstein_uhlenbeck(s):
    """Return the Ornstein-Uhlenbeck process `dx = -x dt + sqrt(0.5) dW`."""
    x = s.get_value('o.x')
    return [DynamicLaw(target=s.get_value('o.x', order=1), rate=-x), DynamicLaw(target=x, noise=float(np.sqrt(0.5)))]


def _weakening(s):
    """Return the process `dx = -x / (1 + x^2) dt + dW`, whose restoring force weakens far from the origin."""
    x = s.get_value('o.x')
    return [DynamicLaw(target=x, rate=-x / (1 + x**2)), DynamicLaw(target=x, noise=1.0)]


def _rotation(s):
    """Return the rotating linear flow `dx/dt = A x` without noise."""
    x, y = s.get_value('o.x'), s.get_value('o.y')
    return [
        DynamicLaw(target=s.get_value('o.x', order=1), rate=ROTATION[0, 0] * x + ROTATION[0, 1] * y),
        DynamicLaw(target=s.get_value('o.y', order=1), rate=ROTATION[1, 0] * x + ROTATION[1, 1] * y),
    ]


def _shared(s):
    """Return two states that relax at rate 1 and share one unit noise."""
    x, y = s.get_value('o.x'), s.get_value('o.y')
    return [
        DynamicLaw(target=s.get_value('o.x', order=1), rate=-x),
        DynamicLaw(target=s.get_value('o.y', order=1), rate=-y),
        DynamicLaw(target=x, noise=1.0, noise_params={'process': 'common'}),
        DynamicLaw(target=y, noise=1.0, noise_params={'process': 'common'}),
    ]


def _forced(s):
    """Return a rate that depends on time, `-x + sin(t)`, with noise."""
    x = s.get_value('o.x')
    return [
        DynamicLaw(target=s.get_value('o.x', order=1), rate=-x + sin(s.get_value('time'))),
        DynamicLaw(target=x, noise=0.5),
    ]


def _multiplicative(s):
    """Return the rate `-x` with the noise amplitude `0.3 x`."""
    x = s.get_value('o.x')
    return [DynamicLaw(target=s.get_value('o.x', order=1), rate=-x), DynamicLaw(target=x, noise=0.3 * x)]


def _clock(s):
    """Return a rate with an event."""
    x = s.get_value('o.x')
    return [
        DynamicLaw(target=s.get_value('o.x', order=1), rate=-x),
        DynamicLaw(target=x, noise=0.5),
        DynamicLaw(events={'event': {'when': x - 3.0}}),
    ]


def _lag_one(series):
    """Return the lag-1 autocorrelation of a series."""
    centred = series - series.mean()
    return float(np.dot(centred[:-1], centred[1:]) / np.dot(centred, centred))


def test_validation_rejects_an_event_law():
    """Test that validation of a system with an event law under the exact solver reports an error."""
    with pytest.raises(TagError, match='ExactLinearSDESolver'):
        _system(_clock, x=0.0).prepare()


def test_a_nonlinear_drift_is_refused():
    """Test that the weakening restoring force is refused, naming the state and suggesting SDESolver."""
    system = _system(_weakening, n_members=5, x=np.zeros(5))
    with pytest.raises(SolverError, match=r'o\.x.*SDESolver'):
        system.set_params(random_state=0).prepare().simulate(horizon=np.arange(2.0))


def test_a_rate_that_depends_on_time_is_refused():
    """Test that the rate `-x + sin(t)` is refused, naming the state."""
    with pytest.raises(SolverError, match=r'o\.x.*SDESolver'):
        _system(_forced, x=0.0).prepare().simulate(horizon=np.arange(2.0))


def test_a_noise_amplitude_that_depends_on_the_state_is_refused():
    """Test that the noise amplitude `0.3 x` is refused, naming the state."""
    with pytest.raises(SolverError, match=r'noise amplitude of o\.x'):
        _system(_multiplicative, x=1.0).prepare().simulate(horizon=np.arange(2.0))


def test_a_linear_flow_matches_its_matrix_exponential():
    """Test that every frame of the rotating flow equals the exponential of 0.7 A applied to the previous frame."""
    trajectory = _system(_rotation, x=1.0, y=0.5).prepare().simulate(horizon=_horizon(3.5, 0.7))
    frames = np.column_stack([trajectory.get_values('o.x'), trajectory.get_values('o.y')])
    propagator = scipy.linalg.expm(0.7 * ROTATION)
    np.testing.assert_allclose(frames[1:], frames[:-1] @ propagator.T, rtol=0, atol=1e-12)


@pytest.mark.slow
def test_the_variance_after_one_coarse_frame_is_exact():
    """Test that 20000 members started at 0 have the exact variance after one frame of length 1."""
    system = _system(_ornstein_uhlenbeck, n_members=20000, x=0.0).set_params(random_state=0)
    values = system.prepare().simulate(horizon=np.arange(2.0)).get_values('o.x')
    assert float(np.var(values[-1])) == pytest.approx(0.25 * (1 - np.exp(-2)), rel=0.03)


@pytest.mark.slow
def test_a_stationary_series_has_the_exact_autocorrelation():
    """Test that the lag-1 autocorrelation of a coarse series is e^-1, while Euler-Maruyama at the same step gives 0."""
    exact = _system(_ornstein_uhlenbeck, x=0.0).set_params(random_state=0)
    series = exact.prepare().simulate(horizon=np.arange(20001.0)).get_values('o.x')[100:]
    assert _lag_one(series) == pytest.approx(np.exp(-1), abs=0.02)
    numerical = _system(_ornstein_uhlenbeck, SDESolver(dt=1.0), x=0.0).set_params(random_state=0)
    series = numerical.prepare().simulate(horizon=np.arange(20001.0)).get_values('o.x')[100:]
    assert _lag_one(series) == pytest.approx(0.0, abs=0.02)


def test_runs_with_the_same_seed_are_equal():
    """Test that two runs of a linear SDE with random state 0 are equal."""
    first = _system(_ornstein_uhlenbeck, n_members=5, x=0.0).set_params(random_state=0)
    second = _system(_ornstein_uhlenbeck, n_members=5, x=0.0).set_params(random_state=0)
    np.testing.assert_array_equal(
        first.prepare().simulate(horizon=np.arange(6.0)).get_values('o.x'),
        second.prepare().simulate(horizon=np.arange(6.0)).get_values('o.x'),
    )


def test_shared_noise_enters_the_covariance():
    """Test that two states driven by one shared process keep their initial difference times e^-t."""
    system = _system(_shared, x=1.0, y=-1.0).set_params(random_state=0)
    trajectory = system.prepare().simulate(horizon=_horizon(4, 0.5))
    difference = trajectory.get_values('o.x') - trajectory.get_values('o.y')
    np.testing.assert_allclose(difference, 2.0 * np.exp(-trajectory.times), rtol=0, atol=1e-12)
