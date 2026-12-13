"""Share the run helper of the computer science system tests."""

import numpy as np

from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.systems import BaseSystem

from ..conftest import _configured


def _run(system: BaseSystem, until: float, dt: float = 1, random_state: int = 0) -> TrajectoryResult:
    """Return the trajectory of a prepared system simulated with a frame duration and a random state."""
    return _configured(system, random_state=random_state).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
