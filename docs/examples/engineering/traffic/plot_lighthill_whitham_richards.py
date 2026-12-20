"""
# Lighthill-Whitham-Richards traffic

Free-flowing traffic runs into the back of a queue. The boundary between them is a shock, a sudden jump of density
that moves upstream, against the traffic, at a constant speed, as arriving cars join the queue.
"""

# %%
# The example builds `LighthillWhithamRichardsSystem` on a road of 200 cells with free traffic at density 0.3 running
# into a queue at density 0.8, with the Greenshields speed law, and is integrated with SSPRK for one time unit. The
# default blueprint puts the history of the density first, where the shock is the edge that moves left.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import divergence
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

LIGHTHILL_WHITHAM_RICHARDS_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


class LighthillWhithamRichardsElement(Element):
    """Cell of a road with the density `rho`.

    The density interaction of `LighthillWhithamRichardsSystem` holds the free speed `vmax` and the jam density
    `rho_max`.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.closed_open(0, oo)] = 0.3,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho


class LighthillWhithamRichardsSystem(BaseSystem):
    """The Lighthill-Whitham-Richards system.

    It is the conservation of cars with the Greenshields speed law. The density follows `rho_t + (rho V(rho))_x = 0`
    with `V(rho) = vmax (1 - rho / rho_max)` on a road of length 1 with open edges. Free traffic at density `upstream`
    runs into a queue at density `downstream` in the second half of the road, and the shock between them moves at
    `vmax (1 - (upstream + downstream) / rho_max)`. The system has the density `road.rho`.

    Args:
        n_cells:
            The number of cells.

        upstream:
            The density in the first half of the road.

        downstream:
            The density in the second half of the road.

        vmax:
            The speed on an empty road.

        rho_max:
            The jam density.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Lighthill and Whitham 1955
        - Richards 1956
        - Chowdhury, Santen, and Schadschneider 2000
    """

    _topics = ('traffic', 'field', 'conservation law', 'finite volume', 'shocks', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        upstream: float = 0.3,
        downstream: float = 0.8,
        vmax: float = 1.0,
        rho_max: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = LIGHTHILL_WHITHAM_RICHARDS_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_cells = n_cells
        self.upstream = upstream
        self.downstream = downstream
        self.vmax = vmax
        self.rho_max = rho_max

    @staticmethod
    def _get_lighthill_whitham_richards_flux(s: SimpleNamespace) -> Expression:
        """Return the Greenshields flux `vmax rho (1 - rho / rho_max)` of the density."""
        road = s.target
        return s.vmax * road.rho * (1 - road.rho / s.rho_max)

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        density = np.where(np.arange(self.n_cells) < self.n_cells // 2, self.upstream, self.downstream).astype(float)
        space = LatticeSpace(
            self.n_cells,
            spacing=1 / self.n_cells,
            boundary={'rho': 'zero-flux'},
            discretization='finite-volume',
            scheme='godunov',
        )
        road = LighthillWhithamRichardsElement('road', rho=density, space=space)
        flux = self._get_lighthill_whitham_richards_flux
        density = Interaction(
            'density',
            roles={'target': 'road'},
            params={'vmax': self.vmax, 'rho_max': self.rho_max},
            laws=lambda s: [RateLaw(s.target.rho, -divergence([flux(s)]))],
        )
        return System(
            self.label,
            elements=[road],
            interactions=[density],
        )


SYSTEM = 'lighthill_whitham_richards'

system = LighthillWhithamRichardsSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(51) * 0.02, observers=[observer])

# %%
# Shock speed
# -----------
# By the Rankine-Hugoniot condition, the shock between the densities `rho_u = 0.3` and `rho_d = 0.8` should move at
# `vmax (1 - (rho_u + rho_d) / rho_max) = -0.1`, so its position should fall on a line of that slope from the middle of
# the road.

rho = trajectory.get_lattice('road.rho')
x = (np.arange(rho.shape[1]) + 0.5) / rho.shape[1]
fronts = [x[np.argmax(row > 0.55)] for row in rho]
fig, (profiles, front) = plt.subplots(1, 2, figsize=(10, 4))
for index in range(0, len(rho), 10):
    profiles.plot(x, rho[index], label=f't = {trajectory.times[index]:.1f}')
profiles.set_xlabel('position')
profiles.set_ylabel('density')
profiles.set_title('The queue grows upstream')
profiles.legend()
front.plot(trajectory.times, fronts, 'o', markersize=3, label='simulated shock')
front.plot(trajectory.times, 0.5 - 0.1 * trajectory.times, color='black', label='Rankine-Hugoniot speed -0.1')
front.set_xlabel('time')
front.set_ylabel('position of the shock')
front.set_title('The shock moves at the predicted speed')
front.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its shock moves at the Rankine-Hugoniot speed, and its free
# speed is a parameter of the density interaction that stops the traffic at zero.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(LighthillWhithamRichardsSystem())

# Check that the shock between free and queued traffic moves at the Rankine-Hugoniot speed.
trajectory = LighthillWhithamRichardsSystem().prepare().simulate(horizon=_horizon(1, 0.05))
density = trajectory.get_values('road.rho')[-1]
centers = (np.arange(200) + 0.5) / 200
assert math.isclose(centers[np.argmax(np.diff(density))], 0.5 + (1 - 1.1), abs_tol=0.01)

# Check that the free speed is a parameter of the density interaction, set by nested name.
lighthill = LighthillWhithamRichardsSystem(n_cells=20, vmax=2.0).prepare().system_
assert lighthill.get_params()['density__vmax'] == 2.0
assert 'road__vmax' not in lighthill.get_params()
still = lighthill.set_params(density__vmax=0.0).prepare().simulate(horizon=_horizon(0.2, 0.1)).get_values('road.rho')
np.testing.assert_allclose(still[-1], still[0])
