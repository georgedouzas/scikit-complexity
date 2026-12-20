"""
# Generalized logistic growth

Tumours with three exponents of saturation grow along S-shaped curves to the same carrying capacity, and the larger
exponent keeps the growth fast for longer before it stops.
"""

# %%
# The example builds `GeneralizedLogisticSystem` with the logistic fit of Padmanabhan et al. to breast cancer,
# `r = 0.305` and `K = 1221`, and the exponent `p = 2`, and run for 40 days from 10 mm³. The observer saves every frame
# with the default blueprint, whose primary view is the time series of the volume.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.populations import GrowthInteraction, PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class GeneralizedLogisticSystem(BaseSystem):
    """A tumour that saturates at a carrying capacity.

    The growth is `dn/dt = r n (1 - (n / K)^p)`, logistic for `p = 1`.

    The volume follows `n0 K / (n0^p + (K^p - n0^p) exp(-r p t))^(1/p)`. The defaults are the logistic fit to breast
    cancer volumes in mm³ and days. The system has the volume `tumour.x`.

    Args:
        n:
            The initial volume.

        r:
            The growth rate at low density.

        K:
            The carrying capacity.

        p:
            The exponent of the saturation.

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
        - Richards 1959
    """

    _topics = ('tumour growth', 'ode', 'logistic', 'Richards')

    def __init__(
        self,
        *,
        n: float = 10.0,
        r: float = 0.305,
        K: float = 1221.0,
        p: float = 1.0,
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
        self.p = p

    def _build_system(self) -> System:
        """Return the system of a tumour that saturates at a carrying capacity."""
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n)],
            interactions=[GrowthInteraction('growth', target='tumour', r=self.r, K=self.K, p=self.p, form='logistic')],
        )


SYSTEM = 'generalized_logistic'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    GeneralizedLogisticSystem(n=10.0, p=2.0).prepare().simulate(horizon=np.arange(201) * 0.2, observers=[observer])
)

# %%
# Exponents of the saturation
# ---------------------------
# Runs with `p = 0.5`, 1, and 2 should each follow the closed form
# `n0 K / (n0^p + (K^p - n0^p) exp(-r p t))^(1/p)`, and the per capita rate `(dn/dt) / n` should fall from `r` to 0 as
# `1 - (n / K)^p`.

r, K, n0 = 0.305, 1221.0, 10.0
fig, (curves, rates) = plt.subplots(1, 2, figsize=(10, 4))
for p in (0.5, 1.0, 2.0):
    trajectory = GeneralizedLogisticSystem(n=n0, p=p).prepare().simulate(horizon=np.arange(201) * 0.2)
    times, volume = trajectory.times, trajectory.get_values('tumour.x')
    exact = n0 * K / (n0**p + (K**p - n0**p) * np.exp(-r * p * times)) ** (1 / p)
    curves.plot(times, volume, label=f'p = {p}')
    curves.plot(times, exact, '--', color='black', linewidth=0.8)
    rates.plot(volume / K, np.gradient(volume, times) / volume / r, label=f'p = {p}')
curves.set_xlabel('time (days)')
curves.set_ylabel('volume (mm³)')
curves.set_title('Simulations on their closed forms (dashed)')
curves.legend()
rates.set_xlabel('volume / K')
rates.set_ylabel('per capita rate / r')
rates.set_title('The per capita rate falls as 1 - (n / K)^p')
rates.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Generalized logistic growth follows its closed form for an
# exponent other than 1.

check_system(GeneralizedLogisticSystem(n=10.0, p=2.0))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


r, K, p, n0 = 0.305, 1221.0, 2.0, 10.0
run = _run_precise(GeneralizedLogisticSystem(n=n0, r=r, K=K, p=p), until=40.0, dt=1.0)
exact = n0 * K / (n0**p + (K**p - n0**p) * np.exp(-r * p * run.times)) ** (1 / p)
assert np.allclose(run.get_values('tumour.x'), exact, rtol=1e-6)
