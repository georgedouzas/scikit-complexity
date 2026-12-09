"""Test the `_flocks` module of `skcomplex.systems.physics.active_matter`."""

import numpy as np
import pytest

from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.errors import ParameterError
from skcomplex.core.systems import System
from skcomplex.systems.physics.active_matter import (
    GinelliNematicsSystem,
    GregoireChateSystem,
    HeadingAlignmentInteraction,
    VicsekParticleElement,
    VicsekSystem,
)

from ..conftest import _run_observed


@pytest.mark.parametrize('nematic', [False, True])
def test_heading_alignment_takes_the_circular_mean_within_the_unit_distance(nematic):
    """Test that without noise one step gives the circular mean of the headings within the unit distance."""
    x = np.array([[1.0, 1.0], [1.5, 1.0], [1.2, 1.6], [4.0, 4.0]])
    theta = np.array([0.1, 2.9, -0.4, 1.0])
    space = ContinuousSpace(extent=(5.0, 5.0), boundary='periodic')
    flock = VicsekParticleElement('flock', x=x, theta=theta, n_members=4, space=space)
    alignment = HeadingAlignmentInteraction('alignment', target='flock', nematic=nematic, eta=0.0)
    system = System(elements=[flock], interactions=[alignment], random_state=0).prepare()
    values = system.simulate(horizon=1).get_values('flock.theta')[-1]
    close = np.linalg.norm(x[None, :, :] - x[:, None, :], axis=2) <= 1.0
    side = np.where(np.cos(theta[None, :] - theta[:, None]) >= 0, 1, -1) if nematic else 1
    weights = close * side
    expected = np.arctan2((weights * np.sin(theta)).sum(1), (weights * np.cos(theta)).sum(1))
    np.testing.assert_allclose(np.angle(np.exp(1j * (values - expected))), 0.0, atol=1e-12)


def test_vicsek_flocks_at_low_noise_and_disorders_at_high_noise():
    """Test that the polar order of the Vicsek system exceeds 0.9 at low noise and stays small at high noise."""
    ordered = np.asarray(
        _run_observed(VicsekSystem(n_particles=300, random_state=0), 150.0, 10.0).get_values('polarization'),
    )
    disordered = np.asarray(
        _run_observed(VicsekSystem(n_particles=300, eta=0.9, random_state=0), 150.0, 10.0).get_values('polarization'),
    )
    assert ordered[0] < 0.2
    assert ordered[-1] > 0.9
    assert disordered[-3:].mean() < 0.3


def test_gregoire_chate_forms_an_aligned_flock():
    """Test that cohesive particles at low noise align into a flock with a polar order above 0.8."""
    polarization = np.asarray(
        _run_observed(GregoireChateSystem(random_state=0), 300.0, 10.0).get_values('polarization'),
    )
    assert polarization[0] < 0.2
    assert polarization[-5:].mean() > 0.8


def test_ginelli_nematics_orders_an_axis_without_a_direction():
    """Test that nematic alignment orders the axes of the particles while they keep moving both ways along it."""
    trajectory = _run_observed(GinelliNematicsSystem(random_state=0), 200.0, 10.0)
    nematic, polar = np.asarray(trajectory.get_values('nematic_order')), np.asarray(
        trajectory.get_values('polarization'),
    )
    assert nematic[-1] > 0.85
    assert polar[-1] < 0.8


def _neighbors_within_unit_distance(system, until):
    """Return the mean number of other particles within the unit distance over the last frames of a run."""
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(0.0, until + 50.0 / 2, 50.0))
    size = system.size
    counts = []
    for positions in np.asarray(trajectory.get_values('flock.x'))[-5:]:
        gaps = np.abs(positions[:, None, :] - positions[None, :, :])
        distances = np.hypot(*np.moveaxis(np.minimum(gaps, size - gaps), -1, 0))
        counts.append(((distances < 1).sum(axis=1) - 1).mean())
    return float(np.mean(counts))


def test_topological_vicsek_orders_more_with_more_neighbours():
    """Test that aligning with 8 nearest particles orders a flock more than with one.

    The flock is sparse, and the comparison is with aligning to the nearest particle.
    """
    orders = [
        np.asarray(
            _run_observed(
                VicsekSystem(n_particles=100, size=100.0, v0=1.0, neighbors=k, random_state=0),
                200.0,
                10.0,
            ).get_values(
                'polarization',
            ),
        )[-5:].mean()
        for k in (1, 8)
    ]
    assert orders[1] > 0.9
    assert orders[1] > orders[0] + 0.3


def test_topological_neighbourhood_is_not_reciprocal():
    """Test that the nearest neighbourhoods of the initial flock contain pairs that are not mutual, Ex.

    8.10.
    """
    positions = VicsekSystem(n_particles=100, size=100.0, neighbors=1).prepare().system_.elements[0].x
    gaps = np.abs(positions[:, None, :] - positions[None, :, :])
    distances = np.hypot(*np.moveaxis(np.minimum(gaps, 100.0 - gaps), -1, 0))
    np.fill_diagonal(distances, np.inf)
    nearest = distances.argmin(axis=1)
    assert (nearest[nearest] != np.arange(100)).any()


def test_blind_vicsek_flock_stays_disordered():
    """Test that a vision cone too narrow to see anyone leaves the flock as disordered as its noise."""
    seeing = _run_observed(VicsekSystem(n_particles=300, vision=np.pi, random_state=0), 150.0, 10.0).get_values(
        'polarization',
    )
    blind = _run_observed(VicsekSystem(n_particles=300, vision=1e-6, random_state=0), 150.0, 10.0).get_values(
        'polarization',
    )
    assert np.asarray(seeing)[-1] > 0.9
    assert np.asarray(blind)[-3:].mean() < 0.3


def test_long_and_negative_delays_hinder_clustering():
    """Test that a delay of 25 steps and a prediction 2 steps ahead leave fewer neighbours than no delay, Figs.

    8.8-8.9.
        The past headings start at the initial headings.
    """
    settings = {'n_particles': 100, 'size': 50.0, 'v0': 0.15, 'eta': 0.2 / np.pi}
    counts = {
        delay: _neighbors_within_unit_distance(VicsekSystem(**settings, delay=delay), 1500.0) for delay in (0, 25, -2)
    }
    assert counts[25] < 0.7 * counts[0]
    assert counts[-2] < counts[0] / 2


def test_vicsek_refuses_delays_beyond_its_memory_and_combined_variants():
    """Test that a delay beyond the kept headings and a cone with nearest neighbours are refused."""
    with pytest.raises(ParameterError):
        VicsekSystem(n_particles=10, delay=26).prepare()
    with pytest.raises(ParameterError):
        VicsekSystem(n_particles=10, neighbors=4, vision=1.0).prepare()


def test_vicsek_runs_repeat_with_both_seeds():
    """Test that a Vicsek flock with a system seed and a run seed repeats its run exactly."""
    system = VicsekSystem(n_particles=100, size=10, eta=0.1, random_state=4).prepare()
    first = system.set_params(random_state=1).prepare().simulate(horizon=10).get_values('flock.x')
    second = system.set_params(random_state=1).prepare().simulate(horizon=10).get_values('flock.x')
    np.testing.assert_array_equal(first, second)
