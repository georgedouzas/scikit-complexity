"""
# Breaking of a wave train

A train of deep-water waves whose wave number varies along the train obeys the conservation of waves
`k_t + omega(k)_x = 0` with `omega = sqrt(g k)`. The local wave number travels at the group speed
`C(k) = sqrt(g / k) / 2`, so long waves outrun short ones, the wave number piles up where long waves catch up with
short ones, and the profile of `k` steepens into a jump, a break in the wavelength. The space-time image shows the wave
number, one row per saved step with the earliest at the top, with the smooth modulation turning into a moving jump.
"""

# %%
# The example builds `WaveBreakingSystem` with 200 finite-volume cells and the wave number
# `k0 (1 + 0.5 sin x)`. The catalog registers the strong-stability-preserving Runge-Kutta stepper for this system, so it
# is passed explicitly. The observer saves every frame of 0.1 with the default blueprint, whose primary view is the
# space-time image of the wave number.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

FINITE_VOLUME_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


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
    """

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
            components=[
                train,
                Interaction(
                    'action',
                    roles={'target': 'train'},
                    constants={'g': self.g},
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('train.k'),
                            rate=-divergence([sqrt(s.get_value('g') * s.get_value('train.k'))]),
                        ),
                    ],
                ),
            ],
        )


SYSTEM = 'wave_breaking'

system = WaveBreakingSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.1)

# %%
# Breaking time and the conservation of waves
# -------------------------------------------
# Characteristics of the wave number first cross at `t_b = 1 / max(-C'(k0(x)) k0'(x))`, so the steepest slope of the
# wave number should stay moderate before `t_b` and jump up to the resolution of the grid right after it. The finite
# volumes conserve the total number of waves, the integral of `k`, which should stay at its initial value.

times = trajectory.times
numbers = trajectory.get_values('train.k')
spacing = 2 * np.pi / numbers.shape[1]
slope = np.abs(np.diff(numbers, axis=1, append=numbers[:, :1])).max(axis=1) / spacing
grid = np.linspace(0, 2 * np.pi, 2000)
initial = 1 + 0.5 * np.sin(grid)
breaking = 1 / np.max(np.sqrt(1.0) / 4 * initial**-1.5 * 0.5 * np.cos(grid))
drift = np.abs(numbers.sum(axis=1) - numbers[0].sum()) / numbers[0].sum()
fig, (steep, total) = plt.subplots(1, 2, figsize=(10, 4))
steep.semilogy(times, slope, label='trajectory')
steep.axvline(breaking, color='gray', linestyle='--', label=f'predicted breaking time {breaking:.1f}')
steep.set_xlabel('time t')
steep.set_ylabel('steepest slope |k_x|')
steep.set_title('The wave number breaks at the predicted time')
steep.legend()
total.semilogy(times[1:], drift[1:] + 1e-17)
total.set_xlabel('time t')
total.set_ylabel('relative change of the total of k')
total.set_title('The number of waves is conserved to round-off')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the wave number stays smooth before the breaking time,
# steepens after it, and is conserved, and gravity is a constant of the action.

check_system(WaveBreakingSystem())
train = WaveBreakingSystem().prepare().simulate(horizon=12)
numbers = train.get_values('train.k')
jumps = np.abs(np.diff(numbers, axis=1)).max(axis=1)
centers = (np.arange(200) + 0.5) * 2 * np.pi / 200
initial = 1 + 0.5 * np.sin(centers)
breaking = 1 / np.max(0.5 * np.cos(centers) / (4 * initial**1.5))
assert jumps[train.times < 0.7 * breaking].max() < 0.06
assert jumps[-1] > 0.2
np.testing.assert_allclose(numbers.sum(axis=1), numbers[0].sum(), rtol=1e-6)
assert WaveBreakingSystem(n_cells=16, g=2.0).prepare().system_.get_params()['action__g'] == 2.0
