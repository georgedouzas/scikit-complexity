"""Test the `_trails` module of `skcomplex.systems.biology.collective_behaviour`."""

import numpy as np

from skcomplex.systems.biology.collective_behaviour import (
    ActiveWalkersSystem,
)


def test_active_walkers_bundle_trails():
    """Test that attraction to trails makes walkers wear fewer cells of the green than walkers who ignore trails."""
    worn = []
    for attraction in (0.0, 1.0):
        trajectory = (
            ActiveWalkersSystem(attraction=attraction, random_state=0)
            .prepare()
            .system_.set_params(random_state=0)
            .prepare()
            .simulate(horizon=np.arange(301.0))
        )
        worn.append(int((trajectory.get_values('land/ground.G')[-1] > 0.5).sum()))
    assert worn[1] < 0.8 * worn[0]
