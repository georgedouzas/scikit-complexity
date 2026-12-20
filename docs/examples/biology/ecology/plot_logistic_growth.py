"""
# Logistic growth

The population grows almost exponentially while it is small, slows down as it fills the habitat, and levels off at
its carrying capacity of 100 along an S-shaped curve.
"""

# %%
# The example builds `LogisticGrowthSystem` and runs it from a population of two until it has saturated. The observer
# saves every frame with the default blueprint, whose primary view is the time series of the population.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.kinetics import CompartmentElement
from shared.biology.populations import LogisticGrowthInteraction, PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class LogisticGrowthSystem(BaseSystem):
    """A population that grows logistically towards its carrying capacity.

    The system has the population `population`.

    Args:
        n:
            The initial size.

        r:
            The intrinsic growth rate.

        K:
            The carrying capacity.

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
        - Verhulst 1838
    """

    _topics = ('population', 'ode')

    def __init__(
        self,
        *,
        n: float = 10.0,
        r: float = 1.0,
        K: float = 100.0,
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

    def _build_system(self) -> System:
        """Return the system of a population that grows logistically.

        It grows towards its carrying capacity.
        """
        return System(
            self.label,
            elements=[PopulationElement('population', x=self.n)],
            interactions=[LogisticGrowthInteraction('growth', target='population', r=self.r, K=self.K)],
        )


SYSTEM = 'logistic_growth'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    LogisticGrowthSystem(n=2.0, r=0.5, K=100.0).prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])
)

# %%
# Closed-form solution and growth rate
# ------------------------------------
# The logistic law `dn/dt = r n (1 - n / K)` has the solution `n(t) = K / (1 + (K / n0 - 1) exp(-r t))`. The
# simulated population should lie on it, and its growth rate `dn/dt` should be a parabola in `n` that peaks at `K / 2`.

times, population = trajectory.times, trajectory.get_values('population.x')
r, K, n0 = 0.5, 100.0, 2.0
exact = K / (1 + (K / n0 - 1) * np.exp(-r * times))
fig, (curve, rate) = plt.subplots(1, 2, figsize=(10, 4))
curve.plot(times, population, label='simulated')
curve.plot(times, exact, '--', color='black', label='closed form')
curve.axhline(K, color='grey', linestyle=':', label='carrying capacity')
curve.set_xlabel('time')
curve.set_ylabel('population')
curve.set_title('The population follows the logistic curve')
curve.legend()
rate.plot(population[1:], np.diff(population) / np.diff(times), label='simulated')
grid = np.linspace(0, K, 100)
rate.plot(grid, r * grid * (1 - grid / K), '--', color='black', label='r n (1 - n / K)')
rate.axvline(K / 2, color='grey', linestyle=':', label='K / 2')
rate.set_xlabel('population')
rate.set_ylabel('growth rate dn/dt')
rate.set_title('Growth is fastest at half the capacity')
rate.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and Verhulst's logistic growth follows its closed solution
# and saturates at its capacity.


def _run(interaction, n0, until=4.0, dt=0.01):
    """Return the times and the population of one compartment under one interaction."""
    system = System(elements=[CompartmentElement('population', x=n0)], interactions=[interaction])
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return np.asarray(trajectory.times), np.asarray(trajectory.get_values('population.x'))


check_system(LogisticGrowthSystem(n=2.0, r=0.5, K=100.0))

# Check that Verhulst's logistic growth follows its sigmoid towards the capacity.
interaction = LogisticGrowthInteraction('growth', target='population', r=1.0, K=100.0)
times, population = _run(interaction, 2.0)
np.testing.assert_allclose(population, 100.0 / (1 + 49.0 * np.exp(-times)), rtol=1e-4)

# Check that Verhulst's logistic takes the rate, the capacity, and the delay as parameters.
params = LogisticGrowthInteraction('growth', target='population').get_params()
assert {'r', 'K', 'tau'} <= set(params)
assert 'p' not in params

# Check that logistic growth approaches the carrying capacity.
system = System(
    elements=[PopulationElement('p', x=5)],
    interactions=[LogisticGrowthInteraction('g', target='p', r=1.0, K=200)],
)
np.testing.assert_allclose(
    system.prepare().simulate(horizon=np.arange(31.0)).get_values('p.x')[-1],
    200,
    rtol=0.001,
    atol=0.0,
)
