"""
# Kerner-Konhäuser clusters

At an intermediate density, uniform traffic is unstable: a small bump of density grows into a dense cluster, a jam
that keeps its shape and moves around the ring road while the traffic outside it flows freely.
"""

# %%
# The example builds `KernerKonhauserSystem` on a ring of length 10 in 40 cells at density 0.25 with a bump of 0.1,
# and is integrated with SSPRK for 100 time units. The default blueprint puts the history of the density first, where
# the cluster is the bright band.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.engineering.traffic import SpeedAdaptationInteraction
from shared.engineering.traffic_rings import get_density_bump
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

KERNER_KONHAUSER_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01, method_params={'cfl': 0.15})


KERNER_KONHAUSER_OFFSET = 3.72e-6


class KernerKonhauserElement(Element):
    """Cell of a road with the density and the flow of the Kerner-Konhäuser system.

    The density is `rho` and the flow is `q`. The density and the flow are conserved by conservation laws, the flow
    relaxes to the equilibrium flow by a relaxation interaction, and the viscosity adds the rate `mu laplacian(q / rho)`
    to the flow. The interactions of `KernerKonhauserSystem` hold the speeds, times, and viscosity.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.closed_open(0, oo)] = 0.3,
        q: object = 0.21,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.q = q


class KernerKonhauserSystem(BaseSystem):
    """The Kerner-Konhäuser system, where viscous traffic forms moving clusters.

    The clusters are dense, and the traffic flow is viscous. The density and the flow `q = rho v` on a ring road follow
    `rho_t + q_x = 0` and `q_t + (q^2 / rho + c0^2 rho)_x = (rho V(rho) - q) / τ + μ v_xx`, with the equilibrium speed
    `V(rho) = V0 (1 / (1 + exp((rho / rho_max - 0.25) / 0.06)) - 3.72e-6)`. The flow starts in equilibrium with a bump
    of density, which grows into a cluster at intermediate densities. The system has the density `road.rho` and the flow
    `road.q`.

    Args:
        n_cells:
            The number of cells.

        length:
            The length of the ring road.

        density:
            The mean density.

        bump:
            The relative height of the density bump.

        V0:
            The scale of the equilibrium speed.

        rho_max:
            The jam density.

        tau:
            The relaxation time of the speed.

        c0:
            The speed of sound of the traffic pressure `c0^2 rho`.

        mu:
            The viscosity.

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
        - Kerner and Konhäuser 1993
        - Chowdhury, Santen, and Schadschneider 2000
    """

    _topics = ('traffic', 'field', 'conservation law', 'finite volume', 'jams', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 40,
        length: float = 10.0,
        density: float = 0.25,
        bump: float = 0.1,
        V0: float = 1.0,
        rho_max: float = 1.0,
        tau: float = 1.0,
        c0: float = 0.45,
        mu: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = KERNER_KONHAUSER_SOLVER,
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
        self.length = length
        self.density = density
        self.bump = bump
        self.V0 = V0
        self.rho_max = rho_max
        self.tau = tau
        self.c0 = c0
        self.mu = mu

    @staticmethod
    def _get_kerner_konhauser_speed(s: SimpleNamespace) -> Expression:
        """Return the equilibrium speed of a road in the Kerner-Konhäuser system.

        It is `V0 (1 / (1 + exp((rho / rho_max - 0.25) / 0.06)) - 3.72e-6)`.
        """
        return s.V0 * (1 / (1 + exp((s.target.rho / s.rho_max - 0.25) / 0.06)) - KERNER_KONHAUSER_OFFSET)

    @staticmethod
    def _compute_kerner_konhauser_speed(rho: np.ndarray, V0: float, rho_max: float) -> np.ndarray:
        """Return the equilibrium speed of the Kerner-Konhäuser system."""
        return V0 * (1 / (1 + np.exp((rho / rho_max - 0.25) / 0.06)) - KERNER_KONHAUSER_OFFSET)

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        density = self.density
        rho = get_density_bump(self.n_cells, density, self.bump)
        road = KernerKonhauserElement(
            'road',
            rho=rho,
            q=rho * self._compute_kerner_konhauser_speed(rho, self.V0, self.rho_max),
            space=LatticeSpace(self.n_cells, spacing=self.length / self.n_cells, discretization='finite-volume'),
        )
        density = Interaction(
            'density',
            roles={'target': 'road'},
            laws=lambda s: [DynamicLaw(target=s.get_value('road.rho'), rate=-divergence([s.get_value('road.q')]))],
        )
        flow = Interaction(
            'flow',
            roles={'target': 'road'},
            constants={'c0': self.c0},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('road.q'),
                    rate=-divergence(
                        [
                            s.get_value('road.q') ** 2 / s.get_value('road.rho')
                            + s.get_value('c0') ** 2 * s.get_value('road.rho'),
                        ],
                    ),
                ),
            ],
        )
        relaxation = SpeedAdaptationInteraction(
            'relaxation',
            target='road',
            state='q',
            goal=lambda s: s.target.rho * self._get_kerner_konhauser_speed(s),
            time=self.tau,
            constants={'V0': self.V0, 'rho_max': self.rho_max},
        )
        viscosity = Interaction(
            'viscosity',
            roles={'target': 'road'},
            constants={'mu': self.mu},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('road.q'),
                    rate=s.get_value('mu') * laplacian(s.get_value('road.q') / s.get_value('road.rho')),
                ),
            ],
        )
        return System(
            self.label,
            components=[road, density, flow, relaxation, viscosity],
        )


SYSTEM = 'kerner_konhauser'

system = KernerKonhauserSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(501) * 0.2, observers=[observer])

# %%
# Growth of the cluster
# ---------------------
# The bump should grow until the density in the cluster saturates far above the mean 0.25, while the density outside
# falls below it, and the cluster should then keep its shape and travel around the ring.

rho = trajectory.get_lattice('road.rho')
x = (np.arange(rho.shape[1]) + 0.5) * 10.0 / rho.shape[1]
fig, (growth, profiles) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(trajectory.times, rho.max(axis=1), label='largest density')
growth.plot(trajectory.times, rho.min(axis=1), label='smallest density')
growth.axhline(0.25, color='black', linestyle='--', linewidth=0.8, label='mean density')
growth.set_xlabel('time')
growth.set_ylabel('density')
growth.set_title('The bump grows into a cluster')
growth.legend()
for time in (0, 50, 75, 100):
    index = np.argmin(np.abs(trajectory.times - time))
    profiles.plot(x, rho[index], label=f't = {time}')
profiles.set_xlabel('position on the ring')
profiles.set_ylabel('density')
profiles.set_title('A cluster of fixed shape travels')
profiles.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a small bump of density grows into a dense cluster while
# the cars are conserved, and its speeds, times, and viscosity are constants of its interactions.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(KernerKonhauserSystem())

# Check that a small bump of density grows into a dense cluster while the cars are conserved.
trajectory = KernerKonhauserSystem().prepare().simulate(horizon=_horizon(40, 10))
density = trajectory.get_values('road.rho')
assert density[-1].max() > 0.35
assert math.isclose(density.sum(axis=1)[-1], density.sum(axis=1)[0], rel_tol=1e-6)

# Check that the speeds, times, and viscosity are constants of the interactions, set by nested name.
kerner = KernerKonhauserSystem(n_cells=20, c0=0.5).prepare().system_.get_params()
assert (kerner['flow__c0'], kerner['relaxation__V0'], kerner['viscosity__mu']) == (0.5, 1.0, 0.2)
