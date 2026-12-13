"""Test the `_herding` module of `skcomplex.systems.biology.collective_behaviour`."""

import numpy as np

from skcomplex.systems.biology.collective_behaviour import ShepherdingSystem


def test_shepherd_brings_the_flock_to_the_goal():
    """Test Strömbom et al.: collecting and driving bring the centre of the flock to the goal within 200 steps."""
    for seed in range(3):
        trajectory = ShepherdingSystem(random_state=seed).prepare().simulate(horizon=200)
        distances = [
            np.linalg.norm(np.asarray(trajectory.get_agents('sheep', frame).locations, dtype=float).mean(axis=0) - 5.0)
            for frame in range(201)
        ]
        assert distances[0] > 60
        assert min(distances) < 5
        driving = [float(trajectory.get_agents('shepherds', frame).values['driving'][0]) for frame in range(1, 201)]
        assert np.mean(driving) > 0.5


def test_sheep_read_the_weights_of_the_herding():
    """Test that sheep with no weights and no grazing stand still once `set_params` gives them to the herding."""
    system = ShepherdingSystem(random_state=0).prepare().system_
    moving = system.prepare().simulate(horizon=5)
    assert not np.allclose(moving.get_agents('sheep', 5).locations, moving.get_agents('sheep', 0).locations)
    still = system.set_params(herding__weights=(0.0,) * 5, herding__graze=0.0).prepare().simulate(horizon=5)
    np.testing.assert_allclose(still.get_agents('sheep', 5).locations, still.get_agents('sheep', 0).locations)
