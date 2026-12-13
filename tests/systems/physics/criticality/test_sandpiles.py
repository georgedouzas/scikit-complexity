"""Test the `_sandpiles` module of `skcomplex.systems.physics.criticality`."""

import numpy as np
import pytest

from skcomplex.systems.physics.criticality import (
    FixedEnergySandpileSystem,
    SelfOrganizedBranchingSystem,
    ZhangSandpileSystem,
)


@pytest.mark.parametrize(('density', 'active'), [(1.9, False), (2.5, True)])
def test_fixed_energy_sandpile_conserves_grains_and_crosses_its_absorbing_transition(density, active):
    """Test that grains are conserved, and that the activity dies below the critical density and lasts above it."""
    trajectory = FixedEnergySandpileSystem(density=density, random_state=0).prepare().simulate(horizon=np.arange(501))
    heights = np.asarray(trajectory.get_values('pile.height'))
    totals = heights.reshape(len(heights), -1).sum(axis=1)
    assert np.all(totals == round(density * 32 * 32))
    activity = np.asarray(trajectory.get_values('activity'))[-50:]
    assert (activity.min() > 0.05) if active else (activity.max() == 0)


@pytest.mark.slow
def test_zhang_sandpile_relaxes_below_the_threshold_with_avalanches_of_many_sizes():
    """Test that every site ends below the threshold and that avalanches range from single sites to large ones."""
    trajectory = ZhangSandpileSystem(random_state=0).prepare().simulate(horizon=np.arange(101) * 100)
    energies = np.asarray(trajectory.get_values('pile.energy'))
    sizes = np.array([event.size for event in trajectory.events])
    assert energies.max() < 1.0
    assert energies.min() >= 0.0
    assert sizes.min() == 1
    assert sizes.max() > 100


@pytest.mark.slow
def test_self_organized_branching_tunes_itself_to_the_critical_probability():
    """Test that the branching probability organizes itself to `p_c = 1 / 2` from below and from above."""
    for start in (0.3, 0.7):
        p = np.asarray(
            SelfOrganizedBranchingSystem(p=start, random_state=0)
            .prepare()
            .simulate(horizon=np.arange(30001))
            .get_values('tree.p'),
        )
        assert p[-10000:].mean() == pytest.approx(0.5, abs=0.02)


def test_self_organized_branching_records_avalanche_profiles():
    """Test that every avalanche starts from one site, lasts at most the generations, and sums its profile."""
    trajectory = SelfOrganizedBranchingSystem(p=0.5, generations=10, random_state=0).prepare().simulate(horizon=1000)
    assert trajectory.events
    for event in trajectory.events:
        assert event.label == 'avalanche'
        assert event.profile[0] == 1
        assert len(event.profile) <= 10
        assert sum(event.profile) == event.size


@pytest.mark.slow
def test_self_organized_branching_balances_its_dissipation():
    """Test that the avalanches of the second half of a run dissipate one unit of energy on average."""
    trajectory = SelfOrganizedBranchingSystem(p=0.3, random_state=0).prepare().simulate(horizon=100_000)
    sigma, generation = trajectory.get_values('tree.sigma'), trajectory.get_values('tree.g')
    ended = np.flatnonzero(generation == 0)
    ended = ended[ended > generation.size // 2]
    assert sigma[ended].mean() == pytest.approx(1, rel=0.1)
