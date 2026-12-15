"""Test the `_anomalous` module of `skcomplex.systems.physics.soft_matter`."""

import numpy as np
import pytest

from skcomplex.core.analysis import scaling
from skcomplex.core.engine.solvers import FractionalEulerMaruyamaSolver, RungeKuttaSolver, SDESolver
from skcomplex.systems.physics.soft_matter import (
    AnnealedTransientTimeMotionSystem,
    ContinuousTimeRandomWalkSystem,
    FractionalBrownianMotionSystem,
    LevyFlightSystem,
    LevyWalkSystem,
)

from ....conftest import _horizon


def _exponent(trajectory, name, start):
    """Return the scaling exponent of the ensemble mean squared displacement after a time."""
    times = trajectory.times
    squared = np.mean(np.sum(trajectory.get_values(name) ** 2, axis=-1), axis=1)
    late = times > start
    return np.polyfit(np.log(times[late]), np.log(squared[late]), 1)[0]


def test_continuous_time_random_walk_subdiffuses():
    """Test that 10000 walkers with waiting-time exponent 0.5 run to time 10000 spread as t^0.5."""
    system = ContinuousTimeRandomWalkSystem(n_walkers=10000, alpha=0.5, n_dim=1, random_state=0).prepare()
    trajectory = system.simulate(horizon=_horizon(10000, 100))
    assert _exponent(trajectory, 'walkers.x', 100) == pytest.approx(0.5, abs=0.1)


def test_levy_walk_superdiffuses():
    """Test that 2000 walkers with flight-time exponent 1.5 run to time 2000 spread as t^(3 - sigma)."""
    system = LevyWalkSystem(
        n_walkers=2000,
        sigma=1.5,
        n_dim=1,
        solver=RungeKuttaSolver(dt=1.0),
        random_state=0,
    ).prepare()
    trajectory = system.simulate(horizon=_horizon(2000, 20))
    assert _exponent(trajectory, 'walkers.x', 100) == pytest.approx(1.5, abs=0.1)


@pytest.mark.slow
def test_annealed_transient_time_motion_subdiffuses():
    """Test that 10000 walkers with sigma 0.5 and gamma 1 spread as t^(sigma / gamma) at long times."""
    system = AnnealedTransientTimeMotionSystem(n_walkers=10000, sigma=0.5, gamma=1.0, n_dim=1, random_state=0)
    system.set_params(solver=SDESolver(dt=1.0))
    trajectory = system.prepare().simulate(horizon=_horizon(2000, 20))
    assert _exponent(trajectory, 'walkers.x', 100) == pytest.approx(0.5, abs=0.1)


@pytest.mark.extra('analysis')
@pytest.mark.slow
def test_fractional_brownian_motion_has_its_hurst_index():
    """Test that 1000 walkers with H = 0.3 spread as t^0.6, with increments of Hurst exponent 0.3."""
    system = FractionalBrownianMotionSystem(
        n_walkers=1000,
        H=0.3,
        n_dim=1,
        solver=FractionalEulerMaruyamaSolver(dt=0.01),
        random_state=0,
    )
    simulation = system.prepare().simulate(horizon=_horizon(10, 0.01))
    trajectory = simulation
    assert _exponent(trajectory, 'walkers.x', 0.05) == pytest.approx(0.6, abs=0.05)
    steps = np.diff(trajectory.get_values('walkers.x')[:, :100, 0], axis=0)
    exponents = scaling(steps).exponent
    assert np.mean(exponents) == pytest.approx(0.3, abs=0.05)


def test_levy_flight_spreads_as_n_to_one_over_mu():
    """Test that the median distance of 2000 walkers with mu = 1.2 grows as n^(1 / mu)."""
    trajectory = LevyFlightSystem(n_walkers=2000, mu=1.2, random_state=0).prepare().simulate(horizon=np.arange(201))
    distance = np.median(np.linalg.norm(trajectory.get_values('walkers.x')[10:], axis=-1), axis=1)
    slope = np.polyfit(np.log(trajectory.times[10:]), np.log(distance), 1)[0]
    assert slope == pytest.approx(1 / 1.2, abs=0.05)
