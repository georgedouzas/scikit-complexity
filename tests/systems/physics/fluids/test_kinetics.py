"""Test the `_kinetics` module of `skcomplex.systems.physics.fluids`."""

import numpy as np
import pytest

from skcomplex.systems.physics.fluids import DiscreteVelocityBoltzmannSystem, WaveBreakingSystem


def test_wave_breaking_steepens_after_the_breaking_time():
    """Test that the wave number stays smooth before the breaking time, steepens after it, and is conserved."""
    trajectory = WaveBreakingSystem().prepare().simulate(horizon=12)
    numbers = trajectory.get_values('train.k')
    jumps = np.abs(np.diff(numbers, axis=1)).max(axis=1)
    centers = (np.arange(200) + 0.5) * 2 * np.pi / 200
    initial = 1 + 0.5 * np.sin(centers)
    breaking = 1 / np.max(0.5 * np.cos(centers) / (4 * initial**1.5))
    assert jumps[trajectory.times < 0.7 * breaking].max() < 0.06
    assert jumps[-1] > 0.2
    assert numbers.sum(axis=1) == pytest.approx(np.full(len(numbers), numbers[0].sum()))


def test_discrete_velocity_boltzmann_conserves_mass_and_relaxes():
    """Test that the Carleman gas conserves its mass and relaxes to equal densities of both velocities."""
    trajectory = DiscreteVelocityBoltzmannSystem().prepare().simulate(horizon=np.arange(51) * 0.1)
    right, left = trajectory.get_values('gas.f_plus'), trajectory.get_values('gas.f_minus')
    assert (right + left).sum(axis=1) == pytest.approx(np.full(len(right), (right + left)[0].sum()))
    assert np.abs(right - left).max(axis=1)[-1] < 0.05 * np.abs(right - left).max(axis=1)[0]


def test_discrete_velocity_boltzmann_holds_its_speed_and_collisions_on_the_movers():
    """Test that the speed and the collision rate are parameters of both movers, set by nested name."""
    params = DiscreteVelocityBoltzmannSystem(n_cells=16, c=2.0, kappa=0.5).prepare().system_.get_params()
    assert (params['right_movers__c'], params['left_movers__kappa']) == (2.0, 0.5)
    assert WaveBreakingSystem(n_cells=16, g=2.0).prepare().system_.get_params()['action__g'] == 2.0
