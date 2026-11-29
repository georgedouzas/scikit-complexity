"""Share the run helpers of the mathematics system tests."""

from collections.abc import Sequence

from skcomplex.core.components import Observable
from skcomplex.core.engine.runtime import Trajectory
from skcomplex.core.systems import BaseSystem

from ..conftest import _configured


def _run(
    system: BaseSystem,
    until: float,
    dt: float = 1,
    random_state: int = 0,
    observables: Sequence[Observable] = (),
) -> Trajectory:
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return _configured(system, random_state=random_state, observables=observables).prepare().simulate(until, dt=dt)


def _final(system: BaseSystem, until: float) -> Trajectory:
    """Return the trajectory of a system run to `until` with frames at the start and the end only."""
    return _run(system, until, dt=until)
