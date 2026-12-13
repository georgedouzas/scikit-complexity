"""Share the run helpers of the social system tests."""

import numpy as np
import numpy.typing as npt

from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.systems import BaseSystem

from ..conftest import _configured, _horizon


def _run(system: BaseSystem, until: float, *, dt: float | None = None) -> TrajectoryResult:
    """Return the trajectory of a system prepared and run with a fixed random state and its tuned settings."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory: TrajectoryResult, group: str, name: str, frame: int = -1) -> npt.NDArray[np.float64]:
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)
