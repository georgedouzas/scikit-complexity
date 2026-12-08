"""Continuum traffic systems: the density and speed of traffic as fields.

The fields lie along a road.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, erf, exp, oo, pi, sqrt, tanh
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import divergence, laplacian, shifted
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.traffic import SpeedAdaptationInteraction

LIGHTHILL_WHITHAM_RICHARDS_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)
PAYNE_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)
KERNER_KONHAUSER_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01, method_params={'cfl': 0.15})
GKT_TRAFFIC_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01, method_params={'cfl': 0.4})
KERNER_KONHAUSER_OFFSET = 3.72e-6


class GasKineticTrafficElement(Element):
    """Cell of a road with the density `rho` and the flow `Q` of the GKT system.

    The GKT system is the gas-kinetic-based traffic system. The density and the flow are conserved by conservation
    interactions, and the flow relaxes to a dynamic equilibrium speed that brakes on the density and the speed read
    ahead at the interaction point. Lengths are in kilometres and times in hours. The flow interaction of
    `GktTrafficSystem` holds the speeds, times, densities, and the variance prefactor of the traffic.

    Args:
        label:
            The label of the cell or the road.

        rho:
            The initial density in vehicles per kilometre.

        Q:
            The initial flow in vehicles per hour.

        space:
            The lattice of the cells of the road, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import GasKineticTrafficElement
        >>> GasKineticTrafficElement('cell').Q
        1800.0
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.open(0, oo)] = 20.0,
        Q: object = 1800.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.Q = Q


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


class PayneElement(Element):
    """Cell of a road with the density `rho` and the flow `q` of the Payne system.

    The density and the flow are conserved by conservation laws, and the flow relaxes to the Greenshields flow by a
    relaxation interaction. The interactions of `PayneSystem` hold the speed, density, and time of the road.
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


class LighthillWhithamRichardsSystem(BaseSystem):
    """The Lighthill-Whitham-Richards system.

    It is the conservation of cars with the Greenshields speed law. The density follows `rho_t + (rho V(rho))_x = 0`
    with `V(rho) = vmax (1 - rho / rho_max)` on a road of length 1 with open edges. Free traffic at density `upstream`
    runs into a queue at density `downstream` in the second half of the road, and the shock between them moves at
    `vmax (1 - (upstream + downstream) / rho_max)`. The system has the density `road.rho`.

    `simulate()` runs to time 1 in frames 0.05 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.traffic import LighthillWhithamRichardsSystem
        >>> float(LighthillWhithamRichardsSystem(n_cells=10).prepare().system_.elements[0].rho[-1])
        0.8
    """

    _horizon = np.arange(21) * 0.05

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


class PayneSystem(BaseSystem):
    """The Payne system, where the speed of traffic relaxes to the Greenshields speed.

    The speed also anticipates density. The density and the flow `q = rho v` on a ring road of length 1 follow
    `rho_t + q_x = 0` and `q_t + (q^2 / rho + P(rho))_x = (rho V(rho) - q) / τ`, with
    `V(rho) = vmax (1 - rho / rho_max)` and the anticipation pressure `P(rho) = vmax rho / (2 τ rho_max)`. This is the
    speed equation `v_t + v v_x = (V - v) / τ + V'(rho) rho_x / (2 τ rho)` in conservation form. The flow starts in
    equilibrium with a bump of density. The system has the density `road.rho` and the flow `road.q`.

    `simulate()` runs to time 1 in frames 0.05 apart by default.

    Args:
        n_cells:
            The number of cells.

        density:
            The mean density.

        bump:
            The relative height of the density bump.

        vmax:
            The speed on an empty road.

        rho_max:
            The jam density.

        tau:
            The relaxation time of the speed.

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
        - Payne 1971
        - Chowdhury, Santen, and Schadschneider 2000

    Examples:
        >>> from skcomplex.systems.engineering.traffic import PayneSystem
        >>> PayneSystem(n_cells=10).prepare().system_.get_params()['flow__tau']
        0.5
    """

    _horizon = np.arange(21) * 0.05

    _topics = ('traffic', 'field', 'conservation law', 'finite volume', 'pde')

    @staticmethod
    def _get_density_bump(n: int, density: float, bump: float) -> np.ndarray:
        """Return a uniform density on a ring with a smooth bump around the middle.

        The bump has the relative height `bump`.
        """
        centers = (np.arange(n) + 0.5) / n
        return density * (1 + bump * np.exp(-(((centers - 0.5) / 0.05) ** 2)))

    def __init__(
        self,
        *,
        n_cells: int = 200,
        density: float = 0.3,
        bump: float = 0.2,
        vmax: float = 1.0,
        rho_max: float = 1.0,
        tau: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = PAYNE_SOLVER,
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
        self.density = density
        self.bump = bump
        self.vmax = vmax
        self.rho_max = rho_max
        self.tau = tau

    @staticmethod
    def _get_equilibrium_flow(s: SimpleNamespace) -> Expression:
        """Return the equilibrium flow `rho vmax (1 - rho / rho_max)`, with the parameters of the flow."""
        return s.target.rho * s.flow.vmax * (1 - s.target.rho / s.flow.rho_max)

    @staticmethod
    def _get_relaxation_time(s: SimpleNamespace) -> Expression:
        """Return the relaxation time `tau` of the flow."""
        return s.flow.tau

    @staticmethod
    def _get_payne_flux(s: SimpleNamespace) -> Expression:
        """Return the flux `q^2 / rho + P(rho)` of the flow with the anticipation pressure."""
        road = s.target
        return road.q**2 / road.rho + s.vmax * road.rho / (2 * s.tau * s.rho_max)

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        density = self.density
        rho = PayneSystem._get_density_bump(self.n_cells, density, self.bump)
        road = PayneElement(
            'road',
            rho=rho,
            q=rho * self.vmax * (1 - rho / self.rho_max),
            space=LatticeSpace(self.n_cells, spacing=1 / self.n_cells, discretization='finite-volume'),
        )
        density = Interaction(
            'density',
            roles={'target': 'road'},
            laws=lambda s: [RateLaw(s.target.rho, -divergence([s.target.q]))],
        )
        flow = Interaction(
            'flow',
            roles={'target': 'road'},
            params={'vmax': self.vmax, 'rho_max': self.rho_max, 'tau': self.tau},
            laws=lambda s: [RateLaw(s.target.q, -divergence([self._get_payne_flux(s)]))],
        )
        relaxation = SpeedAdaptationInteraction(
            'relaxation',
            target='road',
            state='q',
            goal=PayneSystem._get_equilibrium_flow,
            time=PayneSystem._get_relaxation_time,
        )
        return System(
            self.label,
            elements=[road],
            interactions=[density, flow, relaxation],
        )


class KernerKonhauserSystem(BaseSystem):
    """The Kerner-Konhäuser system, where viscous traffic forms moving clusters.

    The clusters are dense, and the traffic flow is viscous. The density and the flow `q = rho v` on a ring road follow
    `rho_t + q_x = 0` and `q_t + (q^2 / rho + c0^2 rho)_x = (rho V(rho) - q) / τ + μ v_xx`, with the equilibrium speed
    `V(rho) = V0 (1 / (1 + exp((rho / rho_max - 0.25) / 0.06)) - 3.72e-6)`. The flow starts in equilibrium with a bump
    of density, which grows into a cluster at intermediate densities. The system has the density `road.rho` and the flow
    `road.q`.

    `simulate()` runs to time 100 in frames 0.2 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.traffic import KernerKonhauserSystem
        >>> KernerKonhauserSystem(n_cells=10).prepare().system_.get_params()['viscosity__mu']
        0.2
    """

    _horizon = np.arange(501) * 0.2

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
        """Return the components of the system built from its model parameters."""
        density = self.density
        rho = PayneSystem._get_density_bump(self.n_cells, density, self.bump)
        road = KernerKonhauserElement(
            'road',
            rho=rho,
            q=rho * self._compute_kerner_konhauser_speed(rho, self.V0, self.rho_max),
            space=LatticeSpace(self.n_cells, spacing=self.length / self.n_cells, discretization='finite-volume'),
        )
        density = Interaction(
            'density',
            roles={'target': 'road'},
            laws=lambda s: [RateLaw(s.target.rho, -divergence([s.target.q]))],
        )
        flow = Interaction(
            'flow',
            roles={'target': 'road'},
            params={'c0': self.c0},
            laws=lambda s: [RateLaw(s.target.q, -divergence([s.target.q**2 / s.target.rho + s.c0**2 * s.target.rho]))],
        )
        relaxation = SpeedAdaptationInteraction(
            'relaxation',
            target='road',
            state='q',
            goal=lambda s: s.target.rho * self._get_kerner_konhauser_speed(s),
            time=self.tau,
            params={'V0': self.V0, 'rho_max': self.rho_max},
        )
        viscosity = Interaction(
            'viscosity',
            roles={'target': 'road'},
            params={'mu': self.mu},
            laws=lambda s: [RateLaw(s.target.q, s.mu * laplacian(s.target.q / s.target.rho))],
        )
        return System(
            self.label,
            elements=[road],
            interactions=[density, flow, relaxation, viscosity],
        )


class GktTrafficSystem(BaseSystem):
    """The gas-kinetic-based traffic system.

    Drivers brake on the traffic at an interaction point ahead. The density and the flow `Q = rho V` on a ring road
    follow `rho_t + Q_x = 0` and `Q_t + (Q**2 / rho + rho A(rho) V**2)_x = rho (Ve* - V) / tau`, where the dynamic
    equilibrium speed

        Ve* = V0 (1 - (theta + theta_a) / (2 A(rho_max)) (rho_a T / (1 - rho_a / rho_max))**2 B(dV))

    reads the density `rho_a` and the speed `V_a` at the interaction point `x + gamma (1 / rho_max + T V)`, with the
    variances `theta = A(rho) V**2`, the variance prefactor `A(rho) = A0 + dA (tanh((rho - rho_c) / d_rho) + 1)`, the
    dimensionless speed difference `dV = (V - V_a) / sqrt(theta + theta_a)`, and the Boltzmann factor
    `B(d) = 2 (d phi(d) + (1 + d**2) Phi(d))` of the standard normal density `phi` and distribution `Phi`. Lengths are
    in kilometres and times in hours, and the defaults are the calibrated values of Treiber, Hennecke, and Helbing. The
    flow starts in equilibrium with their dipole perturbation of the density, of height `amplitude`. Homogeneous
    traffic is unstable between about 24 and 51 vehicles per kilometre, where the perturbation grows into stop-and-go
    waves whose downstream fronts move against the traffic.

    The system has the density `road.rho` and the flow `road.Q`.

    `simulate()` runs to time 1 in frames 0.0166667 apart by default.

    Args:
        n_cells:
            The number of cells.

        length:
            The length of the ring road in kilometres.

        density:
            The mean density in vehicles per kilometre.

        amplitude:
            The height of the dipole perturbation in vehicles per kilometre.

        V0:
            The desired speed in kilometres per hour.

        T:
            The safe time headway in hours.

        tau:
            The relaxation time of the speed in hours.

        rho_max:
            The maximum density in vehicles per kilometre.

        gamma:
            The anticipation factor.

        A0:
            The variance prefactor of free traffic.

        dA:
            The increase of the variance prefactor from free to congested traffic, halved.

        rho_c:
            The density of the transition of the variance prefactor, in vehicles per kilometre.

        d_rho:
            The width of the transition of the variance prefactor, in vehicles per kilometre.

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
        - Treiber, Hennecke, and Helbing 1999
        - arXiv:cond-mat/0012229

    Examples:
        >>> from skcomplex.systems.engineering.traffic import GktTrafficSystem
        >>> GktTrafficSystem(n_cells=10).prepare().system_.get_params()['flow__gamma']
        1.2
    """

    _horizon = np.arange(61) * 0.016666666666666666

    _topics = ('traffic', 'field', 'conservation law', 'finite volume', 'non-local', 'stop-and-go', 'pde')

    @staticmethod
    def _get_variance_prefactor(s: SimpleNamespace, rho: object) -> Expression:
        """Return the variance prefactor at the density `rho`, with the parameters of the namespace of the flow.

        It is `A0 + dA (tanh((rho - rho_c) / d_rho) + 1)`.
        """
        prefactor: Expression = s.A0 + s.dA * (tanh((rho - s.rho_c) / s.d_rho) + 1)
        return prefactor

    def __init__(
        self,
        *,
        n_cells: int = 200,
        length: float = 10.0,
        density: float = 35.0,
        amplitude: float = 2.0,
        V0: float = 110.0,
        T: float = 1.8 / 3600,
        tau: float = 35 / 3600,
        rho_max: float = 160.0,
        gamma: float = 1.2,
        A0: float = 0.008,
        dA: float = 0.02,
        rho_c: float = 43.2,
        d_rho: float = 8.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = GKT_TRAFFIC_SOLVER,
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
        self.amplitude = amplitude
        self.V0 = V0
        self.T = T
        self.tau = tau
        self.rho_max = rho_max
        self.gamma = gamma
        self.A0 = A0
        self.dA = dA
        self.rho_c = rho_c
        self.d_rho = d_rho

    def _check(self) -> None:
        """Raise an error for a variance prefactor or a transition the system cannot take.

        Raises:
            ValidationError:
                The prefactor `A0`, the density `rho_c`, or the width `d_rho` is not positive, or the increase `dA` is
                negative, named in the message.
        """
        super()._check()
        for name, value in (('A0', self.A0), ('rho_c', self.rho_c), ('d_rho', self.d_rho)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        if self.dA < 0:
            error_msg = f'The dA of the system {self.label!r} must not be negative, not {self.dA!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_gkt_momentum_flux(s: SimpleNamespace) -> Expression:
        """Return the flux of the flow.

        It is `Q**2 / rho` plus the traffic pressure `rho A(rho) V**2`.
        """
        road = s.target
        flux: Expression = (1 + GktTrafficSystem._get_variance_prefactor(s, road.rho)) * road.Q**2 / road.rho
        return flux

    @staticmethod
    def _get_gkt_relaxation(s: SimpleNamespace) -> Expression:
        """Return the relaxation `rho (Ve* - V) / tau` of the flow.

        The flow relaxes to the dynamic equilibrium speed of the GKT system. The density and the speed are read at the
        interaction point `x + gamma (1 / rho_max + T V)`, and the braking term grows with the variances
        `theta = A(rho) V**2` of both points and with the Boltzmann factor of their dimensionless speed difference.
        """
        road = s.target
        speed = road.Q / road.rho
        ahead = [s.gamma * (1 / s.rho_max + s.T * speed)]
        density_ahead = shifted(road.rho, ahead)
        speed_ahead = shifted(road.Q / road.rho, ahead)
        variances = GktTrafficSystem._get_variance_prefactor(
            s,
            road.rho,
        ) * speed**2 + GktTrafficSystem._get_variance_prefactor(s, density_ahead) * (speed_ahead**2)
        difference = (speed - speed_ahead) / sqrt(variances)
        boltzmann = 2 * (
            difference * exp(-(difference**2) / 2) / sqrt(2 * pi)
            + (1 + difference**2) * (1 + erf(difference / sqrt(2))) / 2
        )
        gap = density_ahead * s.T / (1 - density_ahead / s.rho_max)
        braking = variances / (2 * GktTrafficSystem._get_variance_prefactor(s, s.rho_max)) * gap**2 * boltzmann
        relaxation: Expression = road.rho * (s.V0 * (1 - braking) - speed) / s.tau
        return relaxation

    def _get_gkt_equilibrium_speed(self, rho: np.ndarray) -> np.ndarray:
        """Return the equilibrium speed of homogeneous GKT traffic.

        It is `Vt**2 / (2 V0) (sqrt(1 + 4 V0**2 / Vt**2) - 1)`.
        """
        prefactors = [
            self.A0 + self.dA * (np.tanh((value - self.rho_c) / self.d_rho) + 1) for value in (rho, self.rho_max)
        ]
        squared = prefactors[1] / prefactors[0] * ((1 / rho - 1 / self.rho_max) / self.T) ** 2
        return np.asarray(squared / (2 * self.V0) * (np.sqrt(1 + 4 * self.V0**2 / squared) - 1))

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        centers = (np.arange(self.n_cells) + 0.5) * self.length / self.n_cells
        start, width, wake = 0.3 * self.length, 0.20125, 0.805
        rho = self.density + self.amplitude * (
            np.cosh((centers - start) / width) ** -2 - width / wake * np.cosh((centers - start - 1.00625) / wake) ** -2
        )
        road = GasKineticTrafficElement(
            'road',
            rho=rho,
            Q=rho * self._get_gkt_equilibrium_speed(rho),
            space=LatticeSpace(self.n_cells, spacing=self.length / self.n_cells, discretization='finite-volume'),
        )
        vehicles = Interaction(
            'density',
            roles={'target': 'road'},
            laws=lambda s: [RateLaw(s.target.rho, -divergence([s.target.Q]))],
        )
        momentum = Interaction(
            'flow',
            roles={'target': 'road'},
            params={
                'V0': self.V0,
                'T': self.T,
                'tau': self.tau,
                'rho_max': self.rho_max,
                'gamma': self.gamma,
                'A0': self.A0,
                'dA': self.dA,
                'rho_c': self.rho_c,
                'd_rho': self.d_rho,
            },
            laws=lambda s: [
                RateLaw(s.target.Q, -divergence([self._get_gkt_momentum_flux(s)])),
                RateLaw(s.target.Q, self._get_gkt_relaxation(s)),
            ],
        )
        return System(
            self.label,
            elements=[road],
            interactions=[vehicles, momentum],
        )
