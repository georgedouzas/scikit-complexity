"""Test the `_active_passive` module of `skcomplex.systems.physics.active_matter`."""

from pathlib import Path

import numpy as np
import pytest

from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import NumbaBackend
from skcomplex.core.engine.solvers import SDESolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.physics.active_matter import (
    ActivePassiveFlockingSystem,
    FlockingAgentElement,
    TargetSpeedInteraction,
    VelocityFlockingInteraction,
)

from ....conftest import _horizon

LAST_TEN_TIME_UNITS = 20
DEFAULTS = Path(__file__).parent / 'active_passive_defaults.npz'
BACKENDS = [pytest.param(NumbaBackend(), id='numba'), pytest.param('auto', id='default')]


def _crowd(positions, velocities, interactions, *, backend, solver='auto', size=100.0):
    """Return a crowd of agents in a periodic box under the given interactions, ready to run."""
    box = ContinuousSpace(extent=(size, size), boundary='periodic')
    agents = FlockingAgentElement(
        'agents',
        x=np.asarray(positions, dtype=float),
        values={"x'": np.asarray(velocities, dtype=float)},
        n_members=len(positions),
        space=box,
    )
    system = System(
        'crowd',
        elements=[agents],
        interactions=interactions,
        space=box,
        solver=solver,
        backend=backend,
        random_state=0,
    )
    return system.prepare()


@pytest.mark.parametrize('backend', BACKENDS)
def test_target_speed_brings_every_agent_to_its_own_target_speed(backend):
    """Test that three isolated agents without noise or flocking relax to their own target speeds 0, 0.02, and 0.05."""
    propulsion = TargetSpeedInteraction('propulsion', target='agents', mu=10.0, v0=[0.0, 0.02, 0.05], eta=0.0)
    positions = [[10.0, 10.0], [50.0, 50.0], [90.0, 90.0]]
    velocities = [[0.03, 0.0], [0.01, 0.0], [0.0, 0.03]]
    crowd = _crowd(positions, velocities, [propulsion], backend=backend, solver=SDESolver(dt=0.01))
    speeds = np.linalg.norm(crowd.simulate(horizon=_horizon(2, 0.5)).get_values("agents.x'")[-1], axis=-1)
    assert speeds[0] == pytest.approx(0.0, abs=1e-6)
    assert speeds[1:].tolist() == pytest.approx([0.02, 0.05], rel=1e-3)


@pytest.mark.parametrize('backend', BACKENDS)
def test_target_speed_gives_every_agent_its_own_noise(backend):
    """Test that of two isolated agents at rest with target speed 0, only the one of noise amplitude 1 moves."""
    propulsion = TargetSpeedInteraction('propulsion', target='agents', v0=0.0, eta=[0.0, 1.0])
    positions = [[10.0, 10.0], [60.0, 60.0]]
    crowd = _crowd(positions, np.zeros((2, 2)), [propulsion], backend=backend, solver=SDESolver(dt=0.01))
    velocities = crowd.simulate(horizon=_horizon(0.01, 0.01)).get_values("agents.x'")[-1]
    assert velocities[0].tolist() == [0.0, 0.0]
    assert np.linalg.norm(velocities[1]) > 0.0


@pytest.mark.parametrize('backend', BACKENDS)
def test_velocity_flocking_gives_every_agent_its_own_strength(backend):
    """Test that of two neighbouring agents of flocking strengths 1 and 0, only the first turns to the other."""
    flocking = VelocityFlockingInteraction('flocking', target='agents', alpha=[1.0, 0.0], reach=0.2)
    crowd = _crowd([[0.5, 0.5], [0.55, 0.5]], [[1.0, 0.0], [0.0, 1.0]], [flocking], backend=backend, size=1.0)
    velocities = crowd.simulate(horizon=_horizon(0.01, 0.01)).get_values("agents.x'")[-1]
    assert velocities[0].tolist() == pytest.approx([1.0, 0.01], abs=1e-6)
    assert velocities[1].tolist() == pytest.approx([0.0, 1.0], abs=1e-6)


def _distances(alpha, seed):
    """Return the mean distances within the active and the passive agents at the end of a run of figure 10.7."""
    found = ActivePassiveFlockingSystem(alpha=alpha, random_state=seed).prepare().simulate(horizon=_horizon(50, 0.5))
    return tuple(
        found.get_values(name)[-LAST_TEN_TIME_UNITS:].mean() for name in ('active_distance', 'passive_distance')
    )


def test_active_passive_flocking_keeps_its_trajectory_with_the_defaults():
    """Test that the defaults give the trajectory saved before the second population was added, within 1e-10."""
    trajectory = ActivePassiveFlockingSystem(n_agents=114, random_state=0).prepare().simulate(horizon=_horizon(5, 0.5))
    saved = np.load(DEFAULTS)
    np.testing.assert_allclose(trajectory.times, saved['times'], rtol=0.0, atol=1e-10)
    names = {'positions': 'agents.x', 'velocities': "agents.x'"}
    for name in set(saved.files) - {'times'}:
        found = trajectory.get_values(names.get(name, name))
        np.testing.assert_allclose(found, saved[name], rtol=0.0, atol=1e-10, err_msg=name)


def test_active_passive_flocking_flocks_the_second_population_when_asked():
    """Test that a second population of the parameters of the first flocks as a crowd of only active agents."""
    common = {'n_agents': 114, 'random_state': 1, 'alpha': 1.0, 'v0': 0.02, 'eta': 0.1}
    second = {'passive_alpha': 1.0, 'passive_v0': 0.02, 'passive_eta': 0.1}
    halves = ActivePassiveFlockingSystem(n_active=57, **common, **second).prepare().simulate(horizon=_horizon(30, 0.5))
    active = ActivePassiveFlockingSystem(n_active=114, **common).prepare().simulate(horizon=_horizon(30, 0.5))
    for name in ('agents.x', "agents.x'"):
        np.testing.assert_allclose(halves.get_values(name), active.get_values(name), rtol=0.0, atol=1e-10)
    polarization = active.get_values('polarization')
    assert polarization[0] < 0.3
    assert polarization[-LAST_TEN_TIME_UNITS:].mean() > 0.9


def test_active_passive_flocking_runs_a_panicked_crowd():
    """Test that panicked agents of section 10.5 move faster than the calm ones, and that noise moves them alone."""
    panic = {'passive_alpha': 0.1, 'passive_v0': 0.05, 'passive_eta': 10.0}
    crowd = ActivePassiveFlockingSystem(n_agents=100, n_active=90, alpha=1.0, v0=0.02, eta=0.1, random_state=0, **panic)
    velocities = crowd.prepare().simulate(horizon=_horizon(10, 0.5)).get_values("agents.x'")[-LAST_TEN_TIME_UNITS:]
    speeds = np.linalg.norm(velocities, axis=-1)
    assert speeds[:, 90:].mean() > speeds[:, :90].mean()
    alone = ActivePassiveFlockingSystem(
        n_agents=2,
        n_active=1,
        v0=0.0,
        eta=0.0,
        size=100.0,
        initial_speed=0.0,
        **panic,
        random_state=0,
    )
    start = {'agents.x': np.array([[10.0, 10.0], [60.0, 60.0]]), "agents.x'": np.zeros((2, 2))}
    final = alone.prepare(start).simulate(horizon=_horizon(0.01, 0.01)).get_values("agents.x'")[-1]
    assert final[0].tolist() == [0.0, 0.0]
    assert np.linalg.norm(final[1]) > 0.0


def test_active_passive_flocking_runs_only_the_second_population():
    """Test that with no agent in the first population the system runs, with its distance and polarization 0."""
    system = ActivePassiveFlockingSystem(n_agents=20, n_active=0, passive_v0=0.02, random_state=0)
    trajectory = system.prepare().simulate(horizon=1.0)
    assert np.all(trajectory.get_values('active_distance') == 0.0)
    assert np.all(trajectory.get_values('polarization') == 0.0)
    assert np.all(trajectory.get_values('passive_distance') > 0.0)


@pytest.mark.slow
def test_active_passive_flocking_gathers_active_agents_with_flocking_on():
    """Test that the settings of figure 10.7 bring the active agents closer together, as a mean over seeds."""
    active, passive = np.mean([_distances(1.0, seed) for seed in range(4)], axis=0)
    assert active < passive - 0.015


@pytest.mark.slow
def test_active_passive_flocking_does_not_gather_active_agents_with_flocking_off():
    """Test that without the flocking force the two mean distances stay within 0.01, as a mean over seeds."""
    active, passive = np.mean([_distances(0.0, seed) for seed in range(4)], axis=0)
    assert active == pytest.approx(passive, abs=0.01)


def test_active_passive_flocking_keeps_passive_agents_near_rest():
    """Test that passive agents move far slower than active ones, as the polar diagrams of figure 10.7 show."""
    system = ActivePassiveFlockingSystem(n_agents=114, random_state=0).prepare()
    velocities = system.simulate(horizon=_horizon(20, 0.5)).get_values("agents.x'")[-1]
    speeds = np.linalg.norm(velocities, axis=-1)
    assert speeds[:45].mean() > 3 * speeds[45:].mean()


def test_active_passive_flocking_slows_passive_agents():
    """Test that passive agents without contact lose their speed at the rate of the propulsion."""
    system = ActivePassiveFlockingSystem(
        n_agents=4,
        n_active=1,
        alpha=0.0,
        eta=0.0,
        size=100.0,
        initial_speed=0.1,
        solver=SDESolver(),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=_horizon(0.2, 0.05))
    speeds = np.linalg.norm(trajectory.get_values("agents.x'")[:, 1:], axis=-1)
    assert speeds[-1] == pytest.approx(speeds[0] * np.exp(-10.0 * 0.2), rel=0.02)


def test_active_passive_flocking_brings_active_agents_to_their_speed():
    """Test that an active agent without contact, noise, or flocking relaxes to its target speed."""
    system = ActivePassiveFlockingSystem(n_agents=3, n_active=3, alpha=0.0, eta=0.0, size=100.0, random_state=0)
    trajectory = system.prepare().simulate(horizon=_horizon(2, 0.1))
    assert np.linalg.norm(trajectory.get_values("agents.x'")[-1], axis=-1) == pytest.approx(0.02, rel=1e-3)


def test_active_passive_flocking_flocks_from_the_velocities_of_both_kinds_without_itself():
    """Test that an active agent follows the velocity of a passive neighbour, and feels nothing with no neighbour."""
    system = ActivePassiveFlockingSystem(
        n_agents=2,
        n_active=1,
        v0=0.0,
        mu=0.0,
        eta=0.0,
        epsilon=0.0,
        size=1.0,
        random_state=0,
    )
    start = {'agents.x': np.array([[0.5, 0.5], [0.55, 0.5]]), "agents.x'": np.array([[0.0, 0.0], [0.0, 1.0]])}
    near = system.prepare(start).simulate(horizon=_horizon(0.01, 0.01))
    assert near.get_values("agents.x'")[-1][0].tolist() == pytest.approx([0.0, 0.01], abs=1e-6)
    alone = {'agents.x': np.array([[0.1, 0.1], [0.6, 0.6]]), "agents.x'": np.array([[1.0, 0.0], [0.0, 1.0]])}
    apart = system.prepare(alone).simulate(horizon=_horizon(0.01, 0.01))
    assert apart.get_values("agents.x'")[-1][0].tolist() == pytest.approx([1.0, 0.0], abs=1e-6)


def test_active_passive_flocking_repels_with_the_force_of_the_book():
    """Test that the repulsion has the size `epsilon (1 - r / (2 r_0))^(3/2)` and pushes overlapping agents apart."""
    system = ActivePassiveFlockingSystem(n_agents=2, n_active=1, alpha=0.0, eta=0.0, mu=0.0, random_state=0)
    gap = 0.025
    start = {'agents.x': np.array([[0.5, 0.5], [0.5 + gap, 0.5]]), "agents.x'": np.zeros((2, 2))}
    final = system.prepare(start).simulate(horizon=_horizon(0.0001, 0.0001))
    force = 25.0 * (1 - gap / 0.05) ** 1.5
    assert final.get_values("agents.x'")[-1][1, 0] == pytest.approx(1e-4 * force, rel=1e-3)
    assert final.get_values("agents.x'")[-1][0, 0] == pytest.approx(-1e-4 * force, rel=1e-3)


def test_active_passive_flocking_puts_the_first_population_first():
    """Test that the group holds the given number of agents of the first population first, the rest after."""
    system = ActivePassiveFlockingSystem(n_agents=10, n_active=4, passive_mu=5.0).prepare().system_
    params = system.get_params()
    assert params['propulsion__v0'].tolist() == [0.02] * 4 + [0.0] * 6
    assert params['propulsion__mu'].tolist() == [10.0] * 4 + [5.0] * 6
    assert params['flocking__alpha'].tolist() == [1.0] * 4 + [0.0] * 6


def test_active_passive_flocking_takes_the_noise_per_step_of_the_book():
    """Test that the noise on a free agent has the variance per step of a uniform force of half-width `eta`."""
    system = ActivePassiveFlockingSystem(
        n_agents=200,
        n_active=200,
        alpha=0.0,
        v0=0.0,
        mu=0.0,
        epsilon=0.0,
        eta=1.0,
        initial_speed=0.0,
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    variance = trajectory.get_values("agents.x'")[-1].var()
    assert variance == pytest.approx(100 * 0.01**2 / 3, rel=0.2)


def test_active_passive_flocking_measures_distance_in_the_periodic_box():
    """Test that the observables record distances within half of the diagonal of the box."""
    system = ActivePassiveFlockingSystem(n_agents=40, n_active=20, random_state=0).prepare()
    trajectory = system.simulate(horizon=2.0)
    assert np.all(trajectory.get_values('active_distance') < 1.0 / np.sqrt(2))
    assert np.all(trajectory.get_values('passive_distance') > 0.0)


def test_active_passive_flocking_rejects_a_wrong_number_of_active_agents():
    """Test that a number of active agents outside the range raises an error naming it."""
    with pytest.raises(ValidationError, match=r'The n_active of .* is -1 .* 0 <= n_active <= n_agents'):
        ActivePassiveFlockingSystem(n_agents=10, n_active=-1).prepare()
    with pytest.raises(ValidationError, match=r'The n_active of .* is 11 .* 0 <= n_active <= n_agents'):
        ActivePassiveFlockingSystem(n_agents=10, n_active=11).prepare()


def test_active_passive_flocking_reads_only_active_noise():
    """Test that passive agents feel no random force, so a passive agent at rest stays at rest."""
    system = ActivePassiveFlockingSystem(
        n_agents=4,
        n_active=2,
        alpha=0.0,
        v0=0.0,
        epsilon=0.0,
        eta=1.0,
        initial_speed=0.0,
        size=100.0,
        random_state=0,
    )
    velocities = system.prepare().simulate(horizon=np.arange(2.0)).get_values("agents.x'")[-1]
    assert np.allclose(velocities[2:], 0.0)
    assert np.abs(velocities[:2]).max() > 0.0


def test_active_passive_flocking_holds_the_repulsion_on_the_interaction():
    """Test that the strength and the exponent of the repulsion are parameters of the repulsion, so 0 stops it."""
    system = ActivePassiveFlockingSystem(
        n_agents=2,
        n_active=1,
        alpha=0.0,
        eta=0.0,
        mu=0.0,
        epsilon=10.0,
        random_state=0,
    )
    built = system.prepare().system_
    assert (built.get_params()['repulsion__epsilon'], built.get_params()['repulsion__exponent']) == (10.0, 1.5)
    start = {'agents.x': np.array([[0.5, 0.5], [0.525, 0.5]]), "agents.x'": np.zeros((2, 2))}
    final = built.set_params(repulsion__epsilon=0.0).prepare(start).simulate(horizon=_horizon(0.0001, 0.0001))
    np.testing.assert_allclose(final.get_values("agents.x'")[-1], 0.0)
