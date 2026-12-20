"""
# Gompertz growth

The tumour volume rises along an S-shaped curve: fast at first, then ever slower as it approaches its carrying
capacity of 1964 mm³.
"""

# %%
# The example builds `GompertzSystem` and runs it for 100 days from a volume of 10 mm³, the breast cancer fit of
# Padmanabhan et al. The observer saves every frame with the default blueprint, whose primary view is the time series
# of the volume.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.kinetics import CompartmentElement
from shared.biology.oncology_growth import GompertzGrowthInteraction
from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class GompertzSystem(BaseSystem):
    """A tumour whose growth slows as the logarithm of the room left.

    The growth is `dn/dt = r n log(K / n)`.

    The volume follows `K exp(log(n0 / K) exp(-r t))` and tends to `K`. The rate is the fitted decay of the
    proliferation of breast cancer, per day, and the capacity is in mm³. The system has the volume `tumour.x`.

    Args:
        n:
            The initial volume.

        r:
            The rate at which the growth slows.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Benzekry et al. 2014
        - Gompertz 1825
    """

    _topics = ('tumour growth', 'ode', 'sigmoid')

    def __init__(
        self,
        *,
        n: float = 10.0,
        r: float = 0.0719,
        K: float = 1964.0,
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
        """Return the system of a tumour whose growth slows as the room left shrinks.

        The growth slows as the logarithm of the room left.
        """
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n)],
            interactions=[GompertzGrowthInteraction('growth', target='tumour', r=self.r, K=self.K)],
        )


SYSTEM = 'gompertz'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = GompertzSystem(n=10.0).prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# Closed-form solution
# --------------------
# The Gompertz law `dn/dt = r n log(K / n)` has the solution `n(t) = K exp(log(n0 / K) exp(-r t))`. The simulated
# volume should lie on it, and `log(log(K / n))` should fall on a straight line of slope `-r`.

times, volume = trajectory.times, trajectory.get_values('tumour.x')
r, K = 0.0719, 1964.0
exact = K * np.exp(np.log(10.0 / K) * np.exp(-r * times))
fig, (curve, line) = plt.subplots(1, 2, figsize=(10, 4))
curve.plot(times, volume, label='simulated')
curve.plot(times, exact, '--', color='black', label='closed form')
curve.axhline(K, color='grey', linestyle=':', label='carrying capacity')
curve.set_xlabel('time (days)')
curve.set_ylabel('volume (mm³)')
curve.set_title('The volume follows the Gompertz curve')
curve.legend()
line.plot(times, np.log(np.log(K / volume)), label='simulated')
line.plot(times, np.log(np.log(K / 10.0)) - r * times, '--', color='black', label='slope -r')
line.set_xlabel('time (days)')
line.set_ylabel('log log(K / n)')
line.set_title('The double logarithm falls linearly')
line.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Gompertz growth from a small tumour follows its closed form and
# approaches the capacity, and the Gompertz interaction alone follows its closed solution.

check_system(GompertzSystem(n=10.0))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


def _run_compartment(interaction, n0, until=4.0, dt=0.01):
    """Return the times and the population of one compartment under one interaction."""
    system = System(elements=[CompartmentElement('population', x=n0)], interactions=[interaction])
    run = system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return np.asarray(run.times), np.asarray(run.get_values('population.x'))


run = _run_precise(GompertzSystem(n=10.0, r=0.0719, K=1964.0), until=150.0, dt=1.0)
exact = 1964.0 * np.exp(np.log(10.0 / 1964.0) * np.exp(-0.0719 * run.times))
assert np.max(np.abs(run.get_values('tumour.x') / exact - 1)) < 1e-6
assert abs(run.get_values('tumour.x')[-1] / 1964.0 - 1) < 1e-3

times, population = _run_compartment(GompertzGrowthInteraction('growth', target='population', r=0.5, K=100.0), 2.0)
np.testing.assert_allclose(population, 100.0 * np.exp(np.log(0.02) * np.exp(-0.5 * times)), rtol=1e-4)
