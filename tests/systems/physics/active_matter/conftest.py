"""Share the helpers and fixtures of the tests below this directory."""

import numpy as np

from skcomplex.core.engine.runtime import TrajectoryResult


def _stationary_polarization(trajectory: TrajectoryResult, start: int) -> float:
    """Return the polarization of a trajectory averaged over its frames from `start` on."""
    return float(np.mean(np.abs(np.asarray(trajectory.get_values('polarization'))[start:])))
