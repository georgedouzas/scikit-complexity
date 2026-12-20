"""
# Exponential growth

A population with a constant per-capita growth rate grows without limit: it doubles in the same time whatever its
size, so its curve bends ever more steeply upwards.
"""

# %%
# The example builds `ExponentialGrowthSystem` with a growth rate of 0.2 and runs it for 20 time units, about six
# doubling times. The observer saves every frame with the default blueprint, whose primary view is the time series of
# the population.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.kinetics import CompartmentElement
from shared.biology.populations import ExponentialGrowthInteraction, PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class ExponentialGrowthSystem(BaseSystem):
    """A population that grows or declines at a constant per-capita rate.

    The system has the population `population`.

    Args:
        n:
            The initial size.

        r:
            The per-capita growth rate.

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
        - Malthus 1798
    """

    _topics = ('population', 'ode')

    def __init__(
        self,
        *,
        n: float = 10.0,
        r: float = 0.1,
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

    def _build_system(self) -> System:
        """Return the system of a population that grows at a constant per-capita rate.

        The population grows or declines.
        """
        return System(
            self.label,
            elements=[PopulationElement('population', x=self.n)],
            interactions=[ExponentialGrowthInteraction('growth', target='population', r=self.r)],
        )


SYSTEM = 'exponential_growth'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    ExponentialGrowthSystem(n=10.0, r=0.2).prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])
)

# %%
# A straight line on a logarithmic scale
# --------------------------------------
# The law `dn/dt = r n` has the solution `n(t) = n0 exp(r t)`, so `log n` grows linearly with slope `r` and the
# population doubles every `log 2 / r`. The simulated population should lie on the straight line.

times, population = trajectory.times, trajectory.get_values('population.x')
r, n0 = 0.2, 10.0
slope = np.polyfit(times, np.log(population), 1)[0]
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(times, population, label='simulated')
ax.semilogy(times, n0 * np.exp(r * times), '--', color='black', label='n0 exp(r t)')
for doubling in np.arange(0, times[-1], np.log(2) / r):
    ax.axvline(doubling, color='grey', linestyle=':', linewidth=0.8)
ax.set_xlabel('time')
ax.set_ylabel('population (log scale)')
ax.set_title(f'Fitted rate {slope:.3f}, system rate {r}; dotted lines every doubling time')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, exponential growth follows its closed solution, and a
# population is a compartment of size one by default.


def _run(interaction, n0, until=4.0, dt=0.01):
    """Return the times and the population of one compartment under one interaction."""
    system = System(elements=[CompartmentElement('population', x=n0)], interactions=[interaction])
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return np.asarray(trajectory.times), np.asarray(trajectory.get_values('population.x'))


check_system(ExponentialGrowthSystem(n=10.0, r=0.2))

# Check that exponential growth follows `n0 exp(r t)`.
times, population = _run(ExponentialGrowthInteraction('growth', target='population', r=0.3), 2.0)
np.testing.assert_allclose(population, 2.0 * np.exp(0.3 * times), rtol=1e-4)

# Check that a population is a compartment whose size starts at 1.
population = PopulationElement('rabbits')
assert isinstance(population, CompartmentElement)
assert population.x == 1.0
