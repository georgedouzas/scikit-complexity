"""Share the run helper of the chemical kinetics system tests."""

import numpy as np

from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.systems import BaseSystem

from ...conftest import _configured


def _run(
    system: BaseSystem,
    until: float,
    dt: float,
    *,
    solver: BaseSolver | None = None,
) -> TrajectoryResult:
    """Return the trajectory of a system, with its tuned solver unless one is given, seeded if it takes a seed."""
    prepared = system.prepare() if solver is None else system.set_params(solver=solver).prepare()
    return _configured(prepared, random_state=0).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
