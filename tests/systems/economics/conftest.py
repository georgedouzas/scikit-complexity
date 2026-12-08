"""Share the run helpers of the economics system tests."""

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.systems import BaseSystem
from skcomplex.core.types import AnyArray, Observable

from ..conftest import _configured, _drive, _horizon


def _simulate(
    system: BaseSystem,
    solver: BaseSolver | None = None,
    *,
    until: float | None,
    dt: float | None = None,
    observables: Sequence[Observable] = (),
    schedule: Mapping[str, Callable[[float], float]] | None = None,
    invariants: Mapping[str, float] | None = None,
    random_state: int | None = None,
) -> TrajectoryResult:
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    if solver is not None:
        system.set_params(solver=solver)
    horizon = _horizon(until, dt)
    data = None if schedule is None else _drive(schedule, np.asarray(horizon, dtype=float))
    configured = _configured(system, observables=observables, invariants=invariants, random_state=random_state)
    return configured.prepare().simulate(horizon, data=data)


def _run(
    system: BaseSystem,
    until: float,
    dt: float | None = None,
    observables: Sequence[Observable] = (),
) -> TrajectoryResult:
    """Return the trajectory of a system run with a fixed random state, with its tuned settings for the others."""
    return _simulate(system, until=until, dt=dt, observables=observables, random_state=0)


def _agents(trajectory: TrajectoryResult, group: str, frame: int) -> Mapping[str, AnyArray]:
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


def _run_observed(
    system: BaseSystem,
    until: float,
    observables: Sequence[Observable] = (),
    invariants: Mapping[str, float] | None = None,
) -> TrajectoryResult:
    """Return the trajectory of a system run with a fixed random state."""
    trajectory = _simulate(system, until=until, random_state=0, observables=observables, invariants=invariants)
    return trajectory
