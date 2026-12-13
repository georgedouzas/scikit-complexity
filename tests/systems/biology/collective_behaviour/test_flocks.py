"""Test the `_flocks` module of `skcomplex.systems.biology.collective_behaviour`."""

import math

import numpy as np
import pytest

from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.systems import System
from skcomplex.systems.biology.collective_behaviour import (
    BirdSwarmSystem,
    BoidElement,
    BoidsSystem,
    FlightInteraction,
    FlockingInteraction,
    HeadingInteraction,
    SpatialBoidElement,
    SpatialFlightInteraction,
)

from ....conftest import _horizon


def test_boids_align():
    """Test that boids starting with random headings become a polarized flock."""
    trajectory = (
        BoidsSystem(random_state=0)
        .prepare()
        .system_.set_params(random_state=0)
        .prepare()
        .simulate(horizon=np.arange(101.0))
    )

    def polarization(frame):
        snapshot = trajectory.get_agents('flock', frame)
        velocity = np.stack([snapshot.values["x'"], snapshot.values["y'"]], axis=1)
        return np.hypot(*(velocity / np.hypot(velocity[:, :1], velocity[:, 1:])).mean(axis=0))

    assert polarization(0) < 0.3
    assert polarization(100) > 0.7


def test_boids_3d_align_in_three_dimensions():
    """Test that boids with only the alignment rule polarize and keep their spread over the depth of the box."""
    system = (
        BoidsSystem(
            n_dim=3,
            n_boids=50,
            size=20.0,
            radius=6.0,
            cohesion=0.0,
            separation=0.0,
            alignment=0.1,
            random_state=0,
        )
        .prepare()
        .system_
    )
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(201.0))

    def polarization(frame):
        velocity = _get_velocity(trajectory.get_agents('flock', frame).values)
        return np.linalg.norm((velocity / np.linalg.norm(velocity, axis=1, keepdims=True)).mean(axis=0))

    assert polarization(0) < 0.3
    assert polarization(200) > 0.9
    depths = trajectory.get_agents('flock', 200).locations[:, 2]
    assert trajectory.get_agents('flock', 200).locations.shape == (50, 3)
    assert np.ptp(depths) > system.space.extent[2] / 2


def test_bird_swarm_flies_together():
    """Test that the swarm reaches the speed `sqrt(alpha / beta)` and stays together."""
    trajectory = BirdSwarmSystem(random_state=0).prepare().simulate(horizon=_horizon(50, 0.5))
    positions, velocities = trajectory.get_values('birds.x')[-1], trajectory.get_values("birds.x'")[-1]
    speeds = np.hypot(velocities[:, 0], velocities[:, 1])
    assert np.median(speeds) == pytest.approx(math.sqrt(2.0), rel=0.1)
    assert np.hypot(*(positions - positions.mean(axis=0)).T).max() < 10.0


def _get_velocity(values):
    """Return the velocities of boids in three dimensions, one row per boid."""
    return np.stack([values[name] for name in ("x'", "y'", "z'")], axis=1)


def _velocities(values, locations, interactions, until=1):
    """Return the group of boids at the last frame of a run in a periodic cube of side 10."""
    velocity = np.asarray(values['velocity'])
    points = np.asarray(locations)
    space = ContinuousSpace(extent=(10.0, 10.0, 10.0), boundary='periodic')
    flock = SpatialBoidElement(
        'flock',
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        values={"x'": velocity[:, 0], "y'": velocity[:, 1], "z'": velocity[:, 2]},
        n_members=len(locations),
        space=space,
    )
    trajectory = (
        System(elements=[flock], interactions=interactions, space=space, random_state=0)
        .prepare()
        .simulate(horizon=until)
    )
    return trajectory.get_agents('flock', until)


def test_spatial_flight_moves_boids_by_velocity_across_the_depth_boundary():
    """Test that every boid moves by its velocity in one step, wrapping around the third side."""
    values = {'velocity': np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])}
    locations = [(1.0, 1.0, 9.5), (2.0, 2.0, 2.0)]
    snapshot = _velocities(values, locations, [SpatialFlightInteraction('flight', target='flock')])
    np.testing.assert_allclose(snapshot.locations, [[1.0, 1.0, 0.5], [3.0, 2.0, 2.0]])


def test_heading_aligns_with_the_velocity_of_the_boids_in_sight():
    """Test that alignment turns a boid to its neighbour and that speeds stay within their bounds."""
    values = {'velocity': np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])}
    heading = HeadingInteraction('heading', target='flock', cohesion=0.0, separation=0.0, alignment=0.5)
    locations = [(5.0, 5.0, 4.0), (5.0, 5.0, 6.0)]
    velocities = _get_velocity(_velocities(values, locations, [heading]).values)
    assert velocities[0][2] > 0.0
    assert velocities[1][0] > 0.0
    assert np.linalg.norm(velocities, axis=1).max() <= 1.0 + 1e-12
    assert np.linalg.norm(velocities, axis=1).min() >= 0.5


def test_heading_steers_towards_far_boids_and_away_from_close_ones():
    """Test that cohesion pulls a boid along the depth towards a far boid and separation pushes it from a close one."""
    values = {'velocity': np.array([[0.5, 0.0, 0.0]] * 2)}
    far = HeadingInteraction('heading', target='flock', cohesion=0.1, separation=0.0, alignment=0.0)
    locations = [(5.0, 5.0, 3.0), (5.0, 5.0, 6.0)]
    velocities = _get_velocity(_velocities(values, locations, [far]).values)
    assert velocities[0][2] == pytest.approx(-velocities[1][2], rel=0.5)
    assert min(velocities[0][2], -velocities[1][2]) > 0.0
    close = HeadingInteraction('heading', target='flock', cohesion=0.0, separation=0.5, alignment=0.0)
    locations = [(5.0, 5.0, 4.8), (5.0, 5.0, 5.2)]
    velocities = _get_velocity(_velocities(values, locations, [close]).values)
    assert velocities[0][2] < 0.0
    assert velocities[1][2] > 0.0


def test_heading_keeps_a_lone_boid_on_course():
    """Test that a boid with no other in sight keeps its velocity."""
    values = {'velocity': np.array([[0.6, 0.0, 0.0]])}
    velocities = _velocities(values, [(5.0, 5.0, 5.0)], [HeadingInteraction('heading', target='flock')]).values
    np.testing.assert_allclose(_get_velocity(velocities), [[0.6, 0.0, 0.0]])


def test_flocking_interaction_steers_by_cohesion_and_separation_with_bounded_speed():
    """Test that two boids steer toward and away from each other across the edge of the torus, at least `min_speed`."""
    space = ContinuousSpace(extent=(30.0, 30.0), boundary='periodic')
    flock = BoidElement(
        'flock',
        x=[29.6, 0.4],
        y=[1.0, 1.0],
        values={"x'": [0.5, 0.0], "y'": [0.0, 0.5]},
        n_members=2,
        space=space,
    )
    system = System(
        elements=[flock],
        interactions=[
            FlockingInteraction('flocking', target='flock', cohesion=0.1, separation=0.5, alignment=0.0),
        ],
        space=space,
        random_state=0,
    )
    snapshot = system.prepare().simulate(horizon=1).get_agents('flock', 1)
    found = np.stack([snapshot.values["x'"], snapshot.values["y'"]], axis=1)
    pull = (0.1 - 0.5) * np.array([0.8, 0.0])
    steered = [np.array([0.5, 0.0]) + pull, np.array([0.0, 0.5]) - pull]
    expected = [vector * max(np.hypot(*vector), 0.5) / np.hypot(*vector) for vector in steered]
    np.testing.assert_allclose(found, expected)


def test_flight_interaction_moves_boids_by_velocity_on_torus():
    """Test that every boid moves by its velocity in one step, wrapping around the torus."""
    space = ContinuousSpace(extent=(30.0, 30.0), boundary='periodic')
    velocity = {"x'": [1.0, -2.0], "y'": [0.5, 0.0]}
    flock = BoidElement('flock', x=[29.5, 1.0], y=[1.0, 2.0], values=velocity, n_members=2, space=space)
    system = System(
        elements=[flock],
        interactions=[FlightInteraction('flight', target='flock')],
        space=space,
        random_state=0,
    )
    snapshot = system.prepare().simulate(horizon=1).get_agents('flock', 1)
    np.testing.assert_allclose(snapshot.locations, [[0.5, 1.5], [29.0, 2.0]])
