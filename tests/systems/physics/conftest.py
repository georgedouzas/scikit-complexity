"""Share the run helpers and the series checks of the physics system tests."""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.systems import BaseSystem
from skcomplex.core.types import Observable

from ..conftest import _configured, _drive, _horizon

ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run_default(
    system: BaseSystem,
    until: float,
    dt: float,
    solver: BaseSolver | None = None,
    observables: Sequence[Observable] = (),
) -> TrajectoryResult:
    """Return the trajectory of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    return _configured(components, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _run(
    system: BaseSystem,
    until: float,
    dt: float,
    solver: BaseSolver = ACCURATE,
    *,
    observables: Sequence[Observable] = (),
    schedule: Mapping[str, Callable[[float], float]] | None = None,
) -> TrajectoryResult:
    """Return the trajectory of a system run to a time, or of its components under a schedule of their parameters."""
    configured = _configured(system.set_params(solver=solver), observables=observables)
    horizon = np.asarray(_horizon(until, dt), dtype=float)
    return configured.prepare().simulate(horizon, data=_drive(schedule, horizon))


def _series(trajectory: TrajectoryResult, *names: str) -> list[npt.NDArray[np.float64]]:
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


def _upward_crossings(times: npt.NDArray[np.float64], values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the interpolated times where a series crosses zero upwards."""
    index = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
    fraction = -values[index] / (values[index + 1] - values[index])
    return times[index] + fraction * (times[index + 1] - times[index])


def _relative_spread(values: npt.NDArray[np.float64]) -> float:
    """Return the range of a conserved quantity relative to its size."""
    return float(np.ptp(values) / max(np.abs(values).max(), 1e-12))


def _run_observed(system: BaseSystem, until: float, dt: float) -> TrajectoryResult:
    """Return the trajectory of a system's run with its tuned observables."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))
