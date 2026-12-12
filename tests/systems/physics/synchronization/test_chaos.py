"""Test the `_chaos` module of `skcomplex.systems.physics.synchronization`."""

import numpy as np
import pytest

from skcomplex.systems.physics.synchronization import (
    AggregateAveragingSynchronizationSystem,
    RosslerDrivenLorenzSystem,
)

from ..conftest import _series


@pytest.mark.parametrize(('kappa', 'synchronized'), [(0.45, True), (0.1, False)])
def test_aggregate_averaging_synchronizes_chaotic_maps(kappa, synchronized):
    """Test that logistic maps synchronize inside the window `1 / 4 < kappa < 3 / 4` and stay apart well below it."""
    trajectory = AggregateAveragingSynchronizationSystem(kappa=kappa).prepare().simulate(horizon=100)
    first, second = _series(trajectory, 'first.x', 'second.x')
    assert (np.abs(first - second)[-20:].max() < 1e-9) == synchronized


@pytest.mark.parametrize(('kappa', 'synchronized'), [(0.2, 0), (0.3, 20), (0.7, 20), (0.8, 0)])
def test_aggregate_averaging_synchronizes_inside_the_sharp_window(kappa, synchronized):
    """Test that every typical orbit synchronizes just inside both ends of `1 / 4 < kappa < 3 / 4` and none outside."""
    system = AggregateAveragingSynchronizationSystem(kappa=kappa)
    count = 0
    for x1, x2 in np.random.default_rng(0).uniform(0.05, 0.95, size=(20, 2)):
        trajectory = system.prepare({'first.x': x1, 'second.x': x2}).simulate(horizon=2000)
        first, second = _series(trajectory, 'first.x', 'second.x')
        count += int(np.abs(first - second)[-200:].max() < 1e-6)
    assert count == synchronized


@pytest.mark.parametrize(
    ('kappa', 'delay', 'synchronized'),
    [(0.4, 0, True), (0.4, 1, True), (0.1, 1, False), (0.7, 1, False), (0.3, 2, True), (0.5, 2, False)],
)
def test_delay_coupled_bernoulli_maps_synchronize_inside_the_linear_window(kappa, delay, synchronized):
    """Test that the Bernoulli maps synchronize when every root of `z^(T+1) - r (1 - kappa) z^T + r kappa` is stable."""
    coefficients = np.zeros(delay + 2)
    coefficients[0], coefficients[1] = 1.0, -1.5 * (1 - kappa)
    coefficients[-1] += 1.5 * kappa
    assert (np.abs(np.roots(coefficients)).max() < 1) == synchronized
    system = AggregateAveragingSynchronizationSystem(kind='bernoulli', r=1.5, kappa=kappa, delay=delay)
    trajectory = system.prepare().simulate(horizon=400)
    first, second = (np.ravel(trajectory.get_values(name)) for name in ('first.x', 'second.x'))
    difference = np.abs(first - second)
    assert (np.minimum(difference, 1 - difference)[-50:].max() < 1e-8) == synchronized
    assert first[-50:].std() > 0.1


def test_rossler_driven_lorenz_synchronizes_generally_above_the_critical_coupling():
    """Test that the two Lorenz copies driven by the Rössler system converge for `k = 8` and not for `k = 2`."""
    errors = []
    for k in (2.0, 8.0):
        trajectory = RosslerDrivenLorenzSystem(k=k).prepare().simulate(horizon=np.arange(10001) * 0.01)
        squares = [
            (np.ravel(trajectory.get_values(f'response.{name}')) - np.ravel(trajectory.get_values(f'auxiliary.{name}')))
            ** 2
            for name in 'xyz'
        ]
        errors.append(np.sqrt(sum(squares))[-2000:].mean())
    assert errors[0] > 5
    assert errors[1] < 1e-3
