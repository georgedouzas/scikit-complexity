"""
# Barkley

Orthogonal stripes of excitation and recovery in Barkley's excitable medium curl into a rotating spiral wave. With a
steeper recovery the spiral is unstable and breaks into many short waves, the spatiotemporal chaos of fibrillation.
"""

# %%
# The example builds `BarkleySystem` on a lattice of 64 by 64 sites spaced by 3, in the regime of a stable spiral, and
# integrates it with Runge-Kutta steps of 0.2. The observer saves every frame with the default blueprint, whose primary
# view is the image of the excitation.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import ReactionDiffusionSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable

BARKLEY_SOLVER = RungeKuttaSolver(dt=0.2)


class BarkleySystem(ReactionDiffusionSystem):
    """Barkley's excitable medium, started from orthogonal stripes.

    The crossing of the stripes curls into a spiral wave.

    The excitation `u` and the recovery `w` start as orthogonal stripes of zeros and ones, so the excited stripe runs
    into recovering tissue on one side only and its free end rotates. With `(a, b, d, epsilon) = (0.6, 0.05, 1, 0.02)`
    the spiral is stable for `gamma = 1`. With `(0.7, 0.05, 1, 0.08)` and `gamma = 3` it breaks up into spatiotemporal
    chaos. The source runs a domain of 300 by 300, and the default lattice covers 192 by 192 with a spacing of 3, wide
    enough for the stable spiral. The system has the excitation `medium.u` and the recovery `medium.w`.

    Args:
        shape:
            The number of rows and columns of the lattice with zero-flux edges.

        spacing:
            The distance between neighbouring sites.

        d:
            The diffusion of the excitation.

        a:
            The inverse slope of the threshold.

        b:
            The offset of the threshold.

        epsilon:
            The ratio of the time scales of the recovery and the excitation.

        gamma:
            The exponent of the excitation in the recovery.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Barkley 1991
        - Datseris and Parlitz 2022
    """

    _topics = ('field', 'excitable media', 'spirals', 'spatiotemporal chaos', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        spacing: float = 3.0,
        d: float = 1.0,
        a: float = 0.6,
        b: float = 0.05,
        epsilon: float = 0.02,
        gamma: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BARKLEY_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='medium',
            label=label,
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
        self.shape: Sequence[int] = shape
        self.spacing = spacing
        self.d = d
        self.a = a
        self.b = b
        self.epsilon = epsilon
        self.gamma = gamma

    def _get_space(self) -> LatticeSpace:
        """Return the reflecting lattice of the shape and the spacing."""
        rows, columns = self.shape
        return LatticeSpace((rows, columns), boundary='reflecting', spacing=self.spacing)

    def _get_states(self) -> dict[str, object]:
        """Return the excitation on one half and the recovery on the other."""
        rows, columns = self.shape
        u, w = np.zeros(self.shape), np.zeros(self.shape)
        u[:, : columns // 2] = 1.0
        w[: rows // 2, :] = 1.0
        return {'u': u, 'w': w}

    def _get_constants(self) -> dict[str, object]:
        """Return the constants of the kinetics."""
        return {'a': self.a, 'b': self.b, 'epsilon': self.epsilon, 'gamma': self.gamma}

    def _get_equations(self) -> Equations:
        """Return the cubic excitation and its slow recovery."""
        return {
            'u': lambda s: s.get_value('medium.u')
            * (1 - s.get_value('medium.u'))
            * (s.get_value('medium.u') - (s.get_value('medium.w') + s.get_value('b')) / s.get_value('a')),
            'w': lambda s: s.get_value('epsilon')
            * (s.get_value('medium.u') ** s.get_value('gamma') - s.get_value('medium.w')),
        }

    def _get_diffusivities(self) -> dict[str, float]:
        """Return the diffusion coefficient of the excitation."""
        return {'u': self.d}


SYSTEM = 'barkley'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    BarkleySystem(solver=RungeKuttaSolver(dt=0.2)).prepare().simulate(horizon=np.arange(101) * 4, observers=[observer])
)

# %%
# Spiral and breakup
# ------------------
# The stable regime should keep one rotating spiral, while the regime `(a, epsilon, gamma) = (0.7, 0.08, 3)` should
# break the wave into many fragments that keep a large part of the medium excited.

chaotic = BarkleySystem(a=0.7, epsilon=0.08, gamma=3.0, solver=RungeKuttaSolver(dt=0.2))
chaos = chaotic.prepare().simulate(horizon=np.arange(101) * 4.0)
fig, (spiral, broken) = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, run, title in ((spiral, trajectory, 'gamma = 1'), (broken, chaos, 'gamma = 3')):
    image = ax.imshow(run.get_lattice('medium.u')[-1], cmap='inferno', origin='lower', vmin=0, vmax=1)
    ax.set_title(f'Excitation at t = 400, {title}')
    ax.set_xlabel('column')
    ax.set_ylabel('row')
fig.colorbar(image, ax=[spiral, broken], label='excitation u')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the stripes of Barkley's medium keep it active, as a
# rotating spiral or as spatiotemporal chaos.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(BarkleySystem(solver=RungeKuttaSolver(dt=0.2)))

check_solver = RungeKuttaSolver(dt=0.2)
stable = BarkleySystem(solver=check_solver).prepare().simulate(horizon=_frames(500, 20))
broken = BarkleySystem(a=0.7, epsilon=0.08, gamma=3.0, solver=check_solver).prepare().simulate(horizon=_frames(500, 20))
assert np.all((stable.get_values('medium.u') > 0.5).mean(axis=1) > 0.01)
assert np.all((broken.get_values('medium.u')[10:] > 0.5).mean(axis=1) > 0.3)
