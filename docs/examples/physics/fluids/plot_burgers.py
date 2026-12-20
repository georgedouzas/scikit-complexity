"""
# Inviscid Burgers equation

In the inviscid Burgers equation `u_t + u u_x = 0` every value of `u` travels at its own speed `u`, so the fast crest
of a sine wave catches up with the slow trough ahead of it. The front steepens until it becomes vertical and a shock
forms at the time `1 / amplitude`, after which the profile is a sawtooth whose shock moves at the mean of the values
on either side. The space-time image shows the field, one row per saved step with the earliest at the top, with the
smooth sine turning into a sharp moving jump.
"""

# %%
# The example builds `BurgersSystem` with 200 finite-volume cells, mean `1.5`, and amplitude `1`. The
# catalog registers the strong-stability-preserving Runge-Kutta stepper for this system, which keeps the shock free of
# new extrema, so it is passed explicitly. The observer saves every frame of 0.01 with the default blueprint, whose
# primary view is the space-time image of the field.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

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

FINITE_VOLUME_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


class BurgersElement(Element):
    """Cells of a field `u` carried by the Burgers equation.

    The equation is `du/dt + d(u^2 / 2)/dx = 0`.

    Args:
        label:
            The label of the line.

        u:
            The initial value, one value per cell or one for all.

        space:
            The lattice of the cells, or `None` for one cell.
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class BurgersSystem(BaseSystem):
    """The inviscid Burgers equation on a periodic interval of length 2 pi.

    Its sine steepens into a shock.

    The cells hold averages updated by MUSCL reconstruction with a minmod limiter and Rusanov fluxes, so the total is
    conserved and the shock forms no new extrema. The shock forms at time `1 / amplitude`. The system has the velocity
    `line.u`.

    Args:
        n_cells:
            The number of cells.

        mean:
            The mean of the initial wave.

        amplitude:
            The amplitude of the initial wave.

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
        - Burgers 1948
        - LeVeque 2002
    """

    _topics = ('field', 'shocks', 'conservation law', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        mean: float = 1.5,
        amplitude: float = 1.0,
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
        self.mean = mean
        self.amplitude = amplitude

    def _build_system(self) -> System:
        """Return the system of a sine that steepens into a shock."""
        spacing = 2 * math.pi / self.n_cells
        centers = (np.arange(self.n_cells) + 0.5) * spacing
        space = LatticeSpace(self.n_cells, spacing=spacing, discretization='finite-volume')
        return System(
            self.label,
            elements=[BurgersElement('line', u=self.mean + self.amplitude * np.sin(centers), space=space)],
            interactions=[
                Interaction(
                    'transport',
                    roles={'target': 'line'},
                    laws=lambda s: [RateLaw(s.target.u, -divergence([s.target.u**2 / 2]))],
                ),
            ],
        )


SYSTEM = 'burgers'

system = BurgersSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 0.01)

# %%
# Shock formation and conservation
# --------------------------------
# Characteristics first cross at `t = 1 / max(-u_0') = 1 / amplitude = 1`, so the steepest slope of the profile should
# grow as `1 / (1 - t)` until then and saturate at the resolution of the grid after it. The finite volumes conserve the
# total of `u`, which should stay at its initial value through the shock.

times = trajectory.times
values = trajectory.get_values('line.u')
spacing = 2 * np.pi / values.shape[1]
slope = np.abs(np.diff(values, axis=1, append=values[:, :1])).max(axis=1) / spacing
drift = np.abs(values.sum(axis=1) - values[0].sum()) / values[0].sum()
fig, (steep, total) = plt.subplots(1, 2, figsize=(10, 4))
steep.semilogy(times, slope, label='trajectory')
early = times < 0.95
steep.semilogy(times[early], 1 / (1 - times[early]), '--', color='black', label='1 / (1 - t)')
steep.axvline(1.0, color='gray', linestyle=':', label='shock time 1 / amplitude')
steep.set_xlabel('time t')
steep.set_ylabel('steepest slope |u_x|')
steep.set_title('The front steepens into a shock at t = 1')
steep.legend()
total.semilogy(times[1:], drift[1:] + 1e-17)
total.set_xlabel('time t')
total.set_ylabel('relative change of the total of u')
total.set_title('The total is conserved to round-off')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(BurgersSystem())
