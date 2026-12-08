"""Share the run helpers and solvers of the oncology system tests."""

from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.systems import BaseSystem

from ...conftest import _configured, _horizon

PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


def _simulate(
    system: BaseSystem,
    until: float,
    dt: float,
    solver: BaseSolver | None,
    random_state: int | None = None,
) -> TrajectoryResult:
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    system = system if solver is None else system.set_params(solver=solver)
    return _configured(system, random_state=random_state).prepare().simulate(_horizon(until, dt))


def _run(system: BaseSystem, until: float, dt: float) -> TrajectoryResult:
    """Return the trajectory of a system integrated tightly."""
    return _simulate(system, until, dt, PRECISE)


def _run_optional_solver(
    system: BaseSystem,
    until: float,
    dt: float,
    solver: BaseSolver | None = None,
) -> TrajectoryResult:
    """Return the trajectory of a system, with its tuned solver unless one is given."""
    return _simulate(system, until, dt, solver, random_state=0)
