"""Kinetic and wave transport systems.

The module covers wave-number conservation with breaking, and discrete-velocity gases.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import divergence
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable

FINITE_VOLUME_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


class CarlemanGasElement(Element):
    """Cells of the Carleman discrete-velocity gas.

    The densities `f_plus` and `f_minus` move at the speeds `c` and `-c`.

    Collisions turn two particles of one velocity into two of the other at the rate `kappa`, so
    `df_plus/dt + c df_plus/dx = kappa (f_minus^2 - f_plus^2)` and the opposite for `f_minus`, which conserves the
    mass and relaxes to the equilibrium `f_plus = f_minus`. The speed and the collision rate belong to the interactions
    of the system.

    Args:
        label:
            The label of the gas.

        f_plus:
            The initial density of right-moving particles, one value per cell or one for all.

        f_minus:
            The initial density of left-moving particles, one value per cell or one for all.

        space:
            The lattice of the cells, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.physics.fluids import CarlemanGasElement
        >>> CarlemanGasElement('site', f_plus=2.0).f_plus
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        f_plus: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        f_minus: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.f_plus = f_plus
        self.f_minus = f_minus


class WaveNumberElement(Element):
    """Cells of the local wave number of deep-water waves.

    The wave number is conserved as `dk/dt + d omega(k)/dx = 0` with `omega = sqrt(g k)`.

    The wave number travels at the group speed `C(k) = sqrt(g / k) / 2`, which falls as the waves shorten, so long
    waves catch up with short ones and the wave number steepens until it breaks. The gravitational acceleration `g`
    belongs to the interaction of the system.

    Args:
        label:
            The label of the wave train.

        k:
            The initial wave number, one value per cell or one for all.

        space:
            The lattice of the cells, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.physics.fluids import WaveNumberElement
        >>> WaveNumberElement('site', k=2.0).k
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        k: Annotated[object, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.k = k


class WaveBreakingSystem(BaseSystem):
    """The kinematic wave equation of deep-water wave trains.

    The interval is periodic of length 2 pi.

    The wave number starts as `k0 (1 + amplitude sin x)` and steepens into a jump, a break of the wavelength, at the
    time `1 / max(-C'(k0(x)) k0'(x))` of the first crossing of characteristics. Finite volumes conserve the total number
    of waves. The system has the wave number `train.k`.

    `simulate()` runs to time 20 in frames 0.5 apart by default.

    Args:
        n_cells:
            The number of cells.

        k0:
            The mean initial wave number.

        amplitude:
            The relative amplitude of the initial modulation, below 1.

        g:
            The gravitational acceleration.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
            The solver of the problem: `'auto'` for strong stability preserving Runge-Kutta steps, the name of a solver,
            or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Whitham 1974
        - Forrest 2018

    Examples:
        >>> from skcomplex.systems.physics.fluids import WaveBreakingSystem
        >>> WaveBreakingSystem(n_cells=16).prepare().simulate(horizon=0).get_values('train.k').shape[1]
        16
    """

    _horizon = np.arange(41) * 0.5

    _topics = ('field', 'waves', 'breaking', 'conservation law', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        k0: float = 1.0,
        amplitude: float = 0.5,
        g: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FINITE_VOLUME_SOLVER,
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
        self.k0 = k0
        self.amplitude = amplitude
        self.g = g

    def _build_system(self) -> System:
        """Return the system of a modulated wave train on a periodic interval of length 2 pi."""
        spacing = 2 * math.pi / self.n_cells
        centers = (np.arange(self.n_cells) + 0.5) * spacing
        space = LatticeSpace(self.n_cells, spacing=spacing, discretization='finite-volume')
        train = WaveNumberElement('train', k=self.k0 * (1 + self.amplitude * np.sin(centers)), space=space)
        return System(
            self.label,
            elements=[train],
            interactions=[
                Interaction(
                    'action',
                    roles={'target': 'train'},
                    params={'g': self.g},
                    laws=lambda s: [RateLaw(s.target.k, -divergence([sqrt(s.g * s.target.k)]))],
                ),
            ],
        )


class DiscreteVelocityBoltzmannSystem(BaseSystem):
    """The Carleman discrete-velocity Boltzmann equation on a periodic line.

    The gas starts from a pulse of right movers.

    A pulse of right-moving particles on a uniform background splits into two moving pulses while collisions relax every
    site towards equal densities, and the total mass stays constant. The system has the densities `gas.f_plus` and
    `gas.f_minus`.

    `simulate()` runs to time 5 in frames 0.1 apart by default.

    Args:
        n_cells:
            The number of cells.

        c:
            The particle speed.

        kappa:
            The collision rate.

        length:
            The length of the line.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
            The solver of the problem: `'auto'` for strong stability preserving Runge-Kutta steps, the name of a solver,
            or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Carleman 1957
        - Gatignol 1975
        - Bellomo et al. 2017

    Examples:
        >>> from skcomplex.systems.physics.fluids import DiscreteVelocityBoltzmannSystem
        >>> DiscreteVelocityBoltzmannSystem(n_cells=16).prepare().simulate(horizon=0).get_values('gas.f_plus').shape[1]
        16
    """

    _horizon = np.arange(51) * 0.1

    _topics = ('field', 'kinetic theory', 'discrete velocities', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        c: float = 1.0,
        kappa: float = 1.0,
        length: float = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FINITE_VOLUME_SOLVER,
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
        self.c = c
        self.kappa = kappa
        self.length = length

    @staticmethod
    def _get_collisions(s: SimpleNamespace) -> Expression:
        """Return the net rate at which collisions turn left movers into right movers.

        The rate is `kappa (f_minus^2 - f_plus^2)`.
        """
        return s.kappa * (s.target.f_minus**2 - s.target.f_plus**2)

    def _build_system(self) -> System:
        """Return the system of a gas on a periodic line that starts from a pulse of right movers."""
        spacing = self.length / self.n_cells
        centers = (np.arange(self.n_cells) + 0.5) * spacing
        pulse = np.exp(-((centers - self.length / 2) ** 2))
        space = LatticeSpace(self.n_cells, spacing=spacing, discretization='finite-volume')
        gas = CarlemanGasElement(
            'gas',
            f_plus=0.5 + pulse,
            f_minus=np.full(self.n_cells, 0.5),
            space=space,
        )
        movers = {'c': self.c, 'kappa': self.kappa}
        return System(
            self.label,
            elements=[gas],
            interactions=[
                Interaction(
                    'right_movers',
                    roles={'target': 'gas'},
                    params=movers,
                    laws=lambda s: [
                        RateLaw(s.target.f_plus, -divergence([s.c * s.target.f_plus])),
                        RateLaw(s.target.f_plus, self._get_collisions(s)),
                    ],
                ),
                Interaction(
                    'left_movers',
                    roles={'target': 'gas'},
                    params=movers,
                    laws=lambda s: [
                        RateLaw(s.target.f_minus, -divergence([-s.c * s.target.f_minus])),
                        RateLaw(s.target.f_minus, -self._get_collisions(s)),
                    ],
                ),
            ],
        )
