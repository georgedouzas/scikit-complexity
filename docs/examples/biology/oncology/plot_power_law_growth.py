"""
# Power-law growth

The tumour volume grows more slowly than an exponential, since only a part of the tumour that scales as a power of its
volume proliferates.
"""

# %%
# The example builds `PowerLawGrowthSystem` and runs it for 40 days from 10 mm³ with the breast cancer fit of
# Padmanabhan et al., `r = 1.32` and `p = 0.58`. The observer saves every frame with the default blueprint, whose
# primary view is the time series of the volume.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.kinetics import CompartmentElement
from shared.biology.oncology_growth import PowerLawGrowthInteraction
from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class PowerLawGrowthSystem(BaseSystem):
    """A tumour whose proliferating part scales as a power of its size.

    The growth is `dn/dt = r n^p`.

    For `p < 1` the volume follows `(n0^(1-p) + (1-p) r t)^(1/(1-p))`, a growth slower than exponential. The defaults
    are the fit to breast cancer volumes in mm³ and days. The system has the volume `tumour.x`.

    Args:
        n:
            The initial volume.

        r:
            The growth rate.

        p:
            The exponent.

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
    """

    _topics = ('tumour growth', 'ode', 'power law')

    def __init__(
        self,
        *,
        n: float = 10.0,
        r: float = 1.32,
        p: float = 0.58,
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
        self.p = p

    def _build_system(self) -> System:
        """Return the system of a tumour whose proliferating part scales as a power of its size.

        The growth is `dn/dt = r n^p`.
        """
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n)],
            interactions=[PowerLawGrowthInteraction('growth', target='tumour', r=self.r, p=self.p)],
        )


SYSTEM = 'power_law_growth'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = PowerLawGrowthSystem(n=10.0).prepare().simulate(horizon=np.arange(201) * 0.2, observers=[observer])

# %%
# Growth rate against volume
# --------------------------
# The system `dn/dt = r n^p` gives a straight line of slope `p` between `log(dn/dt)` and `log(n)`, and the volume
# follows `(n0^(1-p) + (1-p) r t)^(1/(1-p))`.

times, volume = trajectory.times, trajectory.get_values('tumour.x')
r, p = 1.32, 0.58
exact = (10.0 ** (1 - p) + (1 - p) * r * times) ** (1 / (1 - p))
fig, (curve, scaling) = plt.subplots(1, 2, figsize=(10, 4))
curve.plot(times, volume, label='simulated')
curve.plot(times, exact, '--', color='black', label='closed form')
curve.set_xlabel('time (days)')
curve.set_ylabel('volume (mm³)')
curve.set_title('The volume follows the closed form')
curve.legend()
scaling.loglog(volume, np.gradient(volume, times), label='simulated')
scaling.loglog(volume, r * volume**p, '--', color='black', label='r n^p')
scaling.set_xlabel('volume (mm³)')
scaling.set_ylabel('growth rate (mm³ / day)')
scaling.set_title('The growth rate scales as n^0.58')
scaling.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Power-law growth follows `(n0^(1-p) + (1-p) r t)^(1/(1-p))`, and
# the power-law interaction alone follows its closed solution.

check_system(PowerLawGrowthSystem(n=10.0))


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


run = _run_precise(PowerLawGrowthSystem(n=10.0, r=1.32, p=0.58), until=40.0, dt=1.0)
exact = (10.0**0.42 + 0.42 * 1.32 * run.times) ** (1 / 0.42)
assert np.allclose(run.get_values('tumour.x'), exact, rtol=1e-6)

times, population = _run_compartment(PowerLawGrowthInteraction('growth', target='population', r=0.5, p=0.5), 2.0)
np.testing.assert_allclose(population, (np.sqrt(2.0) + 0.25 * times) ** 2, rtol=1e-4)
