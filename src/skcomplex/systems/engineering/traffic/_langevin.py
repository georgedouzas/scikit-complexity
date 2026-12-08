"""Langevin traffic: cars that relax with noise to a speed, and density equations.

The equations are those of the density of the cars. The speed is set by the local density.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import divergence, laplacian
from ....core.components.spaces import BaseSpace, ContinuousSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.traffic import CarElement, OptimalVelocityInteraction, SpeedAdaptationInteraction

LANGEVIN_TRAFFIC_SOLVER = SDESolver(dt=0.01)
TRAFFIC_DENSITY_EQUATION_SOLVER = RungeKuttaSolver(dt=0.1)


class TrafficMomentsElement(Element):
    """Density `rho` and flow `w` of Langevin traffic on a road.

    They are the first two moments of its speeds.

    Args:
        label:
            The label of the road.

        rho:
            The initial density, one value per cell or one for all.

        w:
            The initial flow, one value per cell or one for all.

        space:
            The lattice of the cells of the road, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import TrafficMomentsElement
        >>> TrafficMomentsElement('road').w
        0.25
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        w: object = 0.25,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.w = w


class TrafficMomentsInteraction(Interaction):
    """Closed moment equations of the density `rho` and the flow `w` of Langevin traffic.

    They are `rho_t + w_x = (D rho_x)_x` and `w_t + (2 u w - rho u^2)_x = -gamma (w - rho u) + (D w_x)_x`, with the
    desired speed `u(rho) = u0 (1 - rho / rho_max)` and the diffusion coefficient `D = D1 rho`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the road.

        gamma:
            The relaxation rate of the speed.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density.

        D1:
            The diffusion coefficient per unit density.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import TrafficMomentsInteraction
        >>> TrafficMomentsInteraction('moments', target='road').D1
        0.2
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        u0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        rho_max: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D1: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the closed moment equations of the density and the flow.

        Args:
            context:
                The namespace of the road, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        rho, w = s.target.rho, s.target.w
        speed = LangevinDrivingInteraction._get_target_speed(rho, s)
        self.laws_: list[BaseLaw] = [
            RateLaw(rho.diff(t), -divergence([w]) + laplacian(s.D1 * rho**2 / 2)),
            RateLaw(
                w.diff(t),
                -divergence([2 * speed * w - rho * speed**2])
                - s.gamma * (w - rho * speed)
                + s.D1 * (laplacian(rho * w) + rho * laplacian(w) - w * laplacian(rho)) / 2,
            ),
        ]


class LangevinDrivingInteraction(SpeedAdaptationInteraction):
    """Relaxation of the speed of every car of a ring road, with noise.

    The speed relaxes towards the speed of the local density. The speed `v = x'` follows
    `dv = -gamma (v - u(rho)) dt + sqrt(2 D1 rho) dW`, with the desired speed `u(rho) = u0 (1 - rho / rho_max)` of the
    density `rho`, the inverse of the headway to the next car, an Ornstein-Uhlenbeck relaxation over the time
    `1 / gamma` with a noise that grows with the density.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of cars, in the order they drive.

        gamma:
            The relaxation rate.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density.

        D1:
            The strength of the noise.

        road_length:
            The length of the ring road.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import LangevinDrivingInteraction
        >>> LangevinDrivingInteraction('drive', target='cars', gamma=2.0).state
        "x'"
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 3.0,
        u0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        rho_max: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D1: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        road_length: Annotated[float, RealSet.open(0, oo)] = 100.0,
    ) -> None:
        super().__init__(label, target=target, state="x'")
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1
        self.road_length = road_length

    def _get_goal(self, namespace: SimpleNamespace) -> object:
        """Return the desired speed of the local density of every car."""
        return LangevinDrivingInteraction._get_target_speed(
            LangevinDrivingInteraction._get_local_density(namespace.target.x, namespace.road_length),
            namespace,
        )

    def _get_time(self, namespace: SimpleNamespace) -> object:
        """Return the relaxation time `1 / gamma`."""
        return 1 / namespace.gamma

    def _get_noise(self, namespace: SimpleNamespace) -> object:
        """Return the amplitude `sqrt(2 D1 rho)` of the noise of the local density."""
        return sqrt(
            2 * namespace.D1 * LangevinDrivingInteraction._get_local_density(namespace.target.x, namespace.road_length),
        )

    @staticmethod
    def _get_target_speed(density: Expression, s: SimpleNamespace) -> Expression:
        """Return the desired speed `u(rho) = u0 (1 - rho / rho_max)` at a density."""
        return s.u0 * (1 - density / s.rho_max)

    @staticmethod
    def _get_local_density(x: Expression, road_length: Expression) -> Expression:
        """Return the density seen by every car of a ring road, the inverse of its headway."""
        return 1 / OptimalVelocityInteraction._get_headway(x, road_length)


class LangevinTrafficSystem(BaseSystem):
    """Cars on a ring road whose speeds relax with noise towards a desired speed.

    The local density sets the desired speed. Car `i` follows `dv_i = -gamma (v_i - u(rho_i)) dt + sqrt(2 D(rho_i)) dW`
    with the desired speed `u(rho) = u0 (1 - rho / rho_max)` and the noise intensity `D(rho) = D1 rho`, where the local
    density `rho_i` is the inverse of the headway to the car ahead. Cars start evenly spaced at the speed `u(rho)` of
    the mean density `rho = n_cars / length`. The mean speed stays at `u(rho)`, so the mean flow follows the fundamental
    diagram `rho u(rho)`, and the speeds fluctuate with the variance `D1 rho / gamma`. The uniform flow is linearly
    stable while `u0 rho^2 / rho_max < gamma / 2`, as for the optimal velocity system. Strong noise lets cars pass each
    other, and the headway of a car that has passed the car ahead wraps around the ring.

    The system has the group `cars` of positions `cars.x` and speeds `cars.x'`, car `i + 1` ahead of car `i`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_cars:
            The number of cars.

        length:
            The length of the ring road.

        gamma:
            The relaxation rate of the speed.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density, at which the desired speed vanishes.

        D1:
            The noise intensity per unit density.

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
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.engineering.traffic import LangevinTrafficSystem
        >>> float(LangevinTrafficSystem(n_cars=10, length=20.0).prepare().system_.elements[0].values["x'"][0])
        0.5
    """

    _horizon = np.arange(201.0)

    _topics = ('traffic', 'sde', 'langevin', 'car following')

    def __init__(
        self,
        *,
        n_cars: int = 50,
        length: float = 100.0,
        gamma: float = 3.0,
        u0: float = 1.0,
        rho_max: float = 1.0,
        D1: float = 0.05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = LANGEVIN_TRAFFIC_SOLVER,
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
        self.n_cars = n_cars
        self.length = length
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        density = self.n_cars / self.length
        positions = np.arange(self.n_cars) * self.length / self.n_cars
        cars = CarElement(
            'cars',
            positions,
            values={"x'": np.full(self.n_cars, self.u0 * (1 - density / self.rho_max))},
            n_members=self.n_cars,
            space=ContinuousSpace(extent=(self.length,)),
        )
        driving = LangevinDrivingInteraction(
            'drive',
            target='cars',
            gamma=self.gamma,
            u0=self.u0,
            rho_max=self.rho_max,
            D1=self.D1,
            road_length=self.length,
        )
        return System(self.label, elements=[cars], interactions=[driving])


class TrafficDensityEquationSystem(BaseSystem):
    """The density and flux equations of Langevin traffic on a ring road.

    Their uniform flow breaks into jams. The density `rho` and the flux `w` of cars that relax to the desired speed
    `u(rho) = u0 (1 - rho / rho_max)` at the rate `gamma`, with the diffusion coefficient `D(rho) = D1 rho`, follow the
    moment equations `rho_t + w_x = (D rho_x)_x` and `w_t + (2 u w - rho u^2)_x = -gamma (w - rho u) + (D w_x)_x`,
    closed by expanding the velocity distribution around `u(rho)`. A long density wave of the uniform flow grows when
    the effective diffusion coefficient `D(rho) + ((rho u^2)' - (rho u)'^2) / gamma = D(rho) - rho^2 u'(rho)^2 / gamma`
    is negative, so the flow is unstable above the density `D1 gamma rho_max^2 / u0^2`, and the perturbation grows into
    dense jams. The uniform density starts with independent Gaussian perturbations of relative size `perturbation` in
    every cell, at the flux `rho u(rho)`.

    The system has the density `road.rho` and the flux `road.w`.

    `simulate()` runs to time 400 in frames 4 apart by default.

    Args:
        n_cells:
            The number of cells.

        length:
            The length of the ring road.

        density:
            The mean density.

        gamma:
            The relaxation rate of the speed.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density, at which the desired speed vanishes.

        D1:
            The diffusion coefficient per unit density.

        perturbation:
            The relative standard deviation of the initial density perturbations.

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
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.engineering.traffic import TrafficDensityEquationSystem
        >>> TrafficDensityEquationSystem(n_cells=10, random_state=0).prepare().system_.interactions[0].D1
        0.2
    """

    _horizon = np.arange(101) * 4.0

    _topics = ('traffic', 'field', 'jams', 'instability', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 100,
        length: float = 50.0,
        density: float = 0.5,
        gamma: float = 1.0,
        u0: float = 1.0,
        rho_max: float = 1.0,
        D1: float = 0.2,
        perturbation: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TRAFFIC_DENSITY_EQUATION_SOLVER,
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
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1
        self.perturbation = perturbation

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        rho = self.density * (1 + self.perturbation * rng.standard_normal(self.n_cells))
        space = LatticeSpace(self.n_cells, spacing=self.length / self.n_cells)
        road = TrafficMomentsElement('road', rho=rho, w=rho * self.u0 * (1 - rho / self.rho_max), space=space)
        moments = TrafficMomentsInteraction(
            'moments',
            target='road',
            gamma=self.gamma,
            u0=self.u0,
            rho_max=self.rho_max,
            D1=self.D1,
        )
        return System(self.label, elements=[road], interactions=[moments])
