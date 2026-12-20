"""
# Hutchinson's delayed logistic

A population that responds to its density with a delay overshoots its carrying capacity, crashes below it, and
settles on sustained oscillations around it, because the delay `tau` times the growth rate `r` exceeds π/2.
"""

# %%
# The example builds `HutchinsonSystem` with `r tau = 2`, above the threshold of π/2. The observer saves every fourth
# frame with the default blueprint, whose primary view is the time series of the population.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from shared.biology.populations import LogisticGrowthInteraction, PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class HutchinsonSystem(BaseSystem):
    """Hutchinson's delayed logistic equation.

    It oscillates around `K` when `r * tau` exceeds π/2.

    The history before the start is the initial size. The system has the population `population`.

    Args:
        n:
            The initial size, also its history.

        r:
            The per-capita growth rate at low density.

        K:
            The carrying capacity.

        tau:
            The delay of the density feedback.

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
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Hutchinson 1948
        - Erneux 2009
    """

    _topics = ('population', 'delay', 'oscillation')

    def __init__(
        self,
        *,
        n: float = 50.0,
        r: float = 1.0,
        K: float = 100.0,
        tau: float = 2.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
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
        self.n = n
        self.r = r
        self.K = K
        self.tau = tau

    def _build_system(self) -> System:
        """Return the system of Hutchinson's delayed logistic equation."""
        return System(
            self.label,
            elements=[PopulationElement('population', x=self.n)],
            interactions=[LogisticGrowthInteraction('growth', target='population', r=self.r, K=self.K, tau=self.tau)],
        )


SYSTEM = 'hutchinson'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = (
    HutchinsonSystem(n=50.0, r=1.0, K=100.0, tau=2.0)
    .prepare()
    .simulate(horizon=np.arange(1001) * 0.1, observers=[observer])
)

# %%
# Period of the oscillation
# -------------------------
# Near the threshold the period of the oscillation is `4 tau`, and it lengthens as `r tau` grows. The time between
# successive peaks of the settled oscillation should be somewhat above `4 tau = 8`, and the same at every peak.

times, population = trajectory.times, trajectory.get_values('population.x')
peaks, _ = find_peaks(population)
periods = np.diff(times[peaks])
fig, (series, period) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(times, population)
series.plot(times[peaks], population[peaks], 'o', color='black', label='peaks')
series.axhline(100.0, color='grey', linestyle=':', label='carrying capacity')
series.set_xlabel('time')
series.set_ylabel('population')
series.set_title('Sustained oscillations around K')
series.legend()
period.plot(times[peaks][1:], periods, 'o-', label='time between peaks')
period.axhline(8.0, color='black', linestyle='--', label='4 tau, the period at the threshold')
period.set_ylim(0, 1.5 * periods.max())
period.set_xlabel('time')
period.set_ylabel('period')
period.set_title(f'Period settles at {periods[-1]:.2f}')
period.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(HutchinsonSystem(n=50.0, r=1.0, K=100.0, tau=2.0))
