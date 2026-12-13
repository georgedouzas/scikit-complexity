"""Test the `_swarmalators` module of `skcomplex.systems.physics.synchronization`."""

import numpy as np
import pytest

from skcomplex.systems.physics.synchronization import SwarmalatorsSystem


def _swarm_order(J, K):
    """Return the order parameters `S+`, `S-`, and the phase coherence of swarmalators at the end of a run."""
    trajectory = SwarmalatorsSystem(n_units=60, J=J, K=K, random_state=0).prepare().simulate(horizon=60)
    positions = np.asarray(trajectory.get_values('units.x'))[-1]
    phases = np.asarray(trajectory.get_values('units.theta'))[-1]
    centred = positions - positions.mean(axis=0)
    angles = np.arctan2(centred[:, 1], centred[:, 0])
    return [abs(np.exp(1j * (angles + sign * phases)).mean()) for sign in (1, -1)] + [abs(np.exp(1j * phases).mean())]


@pytest.mark.slow
def test_swarmalators_form_static_states():
    """Test the static phase wave at K = 0, the synchronized disk at K > 0, and the asynchronous disk at K < 0."""
    wave, sync, chaos = _swarm_order(1.0, 0.0), _swarm_order(1.0, 1.0), _swarm_order(0.1, -1.0)
    assert max(wave[:2]) > 0.9
    assert sync[2] > 0.99
    assert max(chaos) < 0.2
