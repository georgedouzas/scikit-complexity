"""Test the `_drivers` module of `skcomplex.systems.engineering.traffic`."""

import time

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.engineering.traffic import (
    CarelessBrakingInteraction,
    CharbonneauTrafficSystem,
    MotoristElement,
    RingRoadDriversSystem,
    SafeDistanceInteraction,
)


def _ordered(trajectory, frame):
    """Return the positions and the speeds of the cars at a frame, sorted by rank."""
    snapshot = trajectory.get_agents('cars', frame)
    order = np.argsort(snapshot.values['rank'])
    return snapshot.values['x'][order], snapshot.values['v'][order]


def _mean_speed(trajectory, start, stop):
    """Return the mean speed of the cars over the frames from `start` to `stop`."""
    return float(np.mean([trajectory.get_agents('cars', frame).values['v'].mean() for frame in range(start, stop + 1)]))


def test_charbonneau_cars_keep_order_and_distance():
    """Test that cars never pass each other or come closer than one unit, and that random braking stops some cars."""
    trajectory = CharbonneauTrafficSystem(n_cars=50, random_state=0).prepare().simulate(horizon=100)
    snapshot = trajectory.get_agents('cars', 100)
    order = np.argsort(snapshot.values['rank'])
    assert np.diff(snapshot.values['x'][order]).min() >= 1.0 - 1e-9
    assert snapshot.values['v'].min() < snapshot.values['v'].max()


@pytest.mark.parametrize(('n_cars', 'eps', 'free'), [(20, 0.0, True), (30, 0.02, False)])
def test_ring_road_drivers_jam_with_errors(n_cars, eps, free):
    """Test that sparse drivers without errors reach the speed limit, and errors of speed jam a denser road."""
    trajectory = RingRoadDriversSystem(n_cars=n_cars, eps=eps, random_state=0).prepare().simulate(horizon=100)
    speeds = trajectory.get_agents('drivers', 100).values['speed']
    assert (speeds.min() == pytest.approx(40.0)) == free


def test_ring_road_drivers_read_the_road_length_from_the_space():
    """Test that drivers keep no road length of their own and stay on the ring of the space's width."""
    system = RingRoadDriversSystem(n_cars=10, length=500.0).prepare().system_
    assert 'road_length' not in system.elements[0].get_params()
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=100)
    positions = np.concatenate([trajectory.get_agents('drivers', frame).locations[:, 0] for frame in range(101)])
    assert positions.min() >= 0.0
    assert positions.max() < 500.0


def test_charbonneau_drivers_brake_independently_and_jam_a_crowded_road():
    """Test that each driver brakes with the probability, so a crowded road averages below 9.5 in its late frames."""
    system = CharbonneauTrafficSystem(n_cars=100, probability=0.1, random_state=1)
    trajectory = system.prepare().simulate(horizon=3000)
    assert _mean_speed(trajectory, 2000, 3000) < 9.5


def test_careless_braking_single_mode_keeps_the_former_rule():
    """Test that braking one random driver per step keeps the mean speed of the crowded road above 9.9."""
    components = CharbonneauTrafficSystem(n_cars=100, probability=0.1, random_state=1).prepare().system_
    trajectory = components.set_params(braking__mode='single', random_state=1).prepare().simulate(horizon=3000)
    assert _mean_speed(trajectory, 2000, 3000) > 9.9


def test_charbonneau_drivers_without_probability_keep_order_and_drive_free_at_the_limit():
    """Test that without random braking no car passes another and the cars with a free road reach the limit."""
    trajectory = CharbonneauTrafficSystem(n_cars=30, probability=0.0, random_state=0).prepare().simulate(horizon=200)
    for frame in range(201):
        x, _ = _ordered(trajectory, frame)
        assert np.diff(x).min() >= 1.0 - 1e-9
    x, v = _ordered(trajectory, 200)
    free = np.append(np.diff(x) >= 5.0 + 10.0, True)
    assert free.any()
    np.testing.assert_array_equal(v[free], 10.0)


def test_charbonneau_drivers_brake_at_random_about_probability_times_cars_per_step():
    """Test that 200 drivers with the probability 0.1 brake at random about 20 times per step."""
    system = CharbonneauTrafficSystem(n_cars=200, probability=0.1, safe_distance=0.5, random_state=0)
    trajectory = system.prepare().simulate(horizon=1000)
    counts = []
    for frame in range(1000):
        _, before = _ordered(trajectory, frame)
        _, after = _ordered(trajectory, frame + 1)
        counts.append(np.count_nonzero(after < np.minimum(before + 1.0, 10.0)))
    assert np.mean(counts) == pytest.approx(20.0, abs=2.0)


def test_charbonneau_road_matches_the_rule_by_hand_without_braking():
    """Test that three cars without random braking follow the speed rule and the gap as computed by hand."""
    cars = MotoristElement('cars', x=[0.0, 4.0, 20.0], v=[5.0, 5.0, 5.0], rank=[0.0, 1.0, 2.0], n_members=3)
    adjust = SafeDistanceInteraction('adjust', target='cars')
    braking = CarelessBrakingInteraction('braking', cars='cars', probability=0.0)
    trajectory = System(elements=[cars], interactions=[adjust, braking], random_state=0).prepare().simulate(horizon=2)
    np.testing.assert_allclose(_ordered(trajectory, 1), [[2.0, 10.0, 26.0], [2.0, 6.0, 6.0]])
    np.testing.assert_allclose(_ordered(trajectory, 2), [[5.0, 17.0, 33.0], [3.0, 7.0, 7.0]])


@pytest.mark.slow
def test_charbonneau_long_road_runs_in_a_minute():
    """Test that 300 cars run 5000 steps in under 60 s with the cars in order and at least the gap apart."""
    start = time.perf_counter()
    trajectory = CharbonneauTrafficSystem(n_cars=300, random_state=0).prepare().simulate(horizon=5000)
    assert time.perf_counter() - start < 60.0
    for frame in range(5001):
        x, _ = _ordered(trajectory, frame)
        assert np.diff(x).min() >= 1.0 - 1e-9


def test_careless_braking_refuses_an_unknown_mode():
    """Test that a mode other than one driver at a time or every driver is refused."""
    cars = MotoristElement('cars', x=[0.0, 5.0], rank=[0.0, 1.0], n_members=2)
    adjust = SafeDistanceInteraction('adjust', target='cars')
    braking = CarelessBrakingInteraction('braking', cars='cars', mode='bogus')
    with pytest.raises(ValidationError, match='mode'):
        System(elements=[cars], interactions=[adjust, braking]).prepare()
