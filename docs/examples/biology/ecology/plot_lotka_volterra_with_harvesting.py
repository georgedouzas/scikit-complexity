"""
# Lotka-Volterra with harvesting

Prey and predators cycle out of phase as in the Lotka-Volterra system, but harvesting both with the same effort shifts
the centre of the cycle: on average there are more prey and fewer predators than without harvesting, Volterra's
principle.
"""

# %%
# The example builds `LotkaVolterraWithHarvestingSystem` with an effort of 0.4 on both species and runs it for about
# five cycles. The observer saves every second frame with the default blueprint, whose primary view is the time series
# of both populations.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.kinetics import CompartmentElement
from shared.biology.populations import (
    ExponentialGrowthInteraction,
    MortalityInteraction,
    PopulationElement,
    PredationInteraction,
)
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class LotkaVolterraWithHarvestingSystem(BaseSystem):
    """Lotka-Volterra predation where both species are harvested.

    The harvest has a constant effort.

    The populations cycle around `prey = (d + predator_harvest) / b` and `predators = (r - prey_harvest) / a`, which are
    also their averages over a cycle. Harvesting raises the average prey and lowers the average predators, and a prey
    harvest above `r` drives the predators extinct. The system has the populations `prey` and `predators`.

    Args:
        prey:
            The initial number of prey.

        predators:
            The initial number of predators.

        r:
            The growth rate of the prey.

        a:
            The rate at which predation removes prey.

        b:
            The rate at which predation feeds predators.

        d:
            The mortality rate of the predators.

        prey_harvest:
            The harvesting effort on the prey.

        predator_harvest:
            The harvesting effort on the predators.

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
        - Volterra 1926
        - Trzaska 2023
    """

    _topics = ('predator-prey', 'ode', 'harvesting', 'oscillation')

    def __init__(
        self,
        *,
        prey: float = 16.0,
        predators: float = 8.0,
        r: float = 1.0,
        a: float = 0.1,
        b: float = 0.05,
        d: float = 0.5,
        prey_harvest: float = 0.4,
        predator_harvest: float = 0.4,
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
        self.prey = prey
        self.predators = predators
        self.r = r
        self.a = a
        self.b = b
        self.d = d
        self.prey_harvest = prey_harvest
        self.predator_harvest = predator_harvest

    def _build_system(self) -> System:
        """Return the system of Lotka-Volterra predation with harvesting.

        Both species are harvested with a constant effort.
        """
        return System(
            self.label,
            elements=[PopulationElement('prey', x=self.prey), PopulationElement('predators', x=self.predators)],
            interactions=[
                ExponentialGrowthInteraction('growth', target='prey', r=self.r),
                PredationInteraction('predation', predator='predators', prey='prey', a=self.a, b=self.b),
                MortalityInteraction('death', target='predators', d=self.d),
                MortalityInteraction('prey_harvest', target='prey', d=self.prey_harvest),
                MortalityInteraction('predator_harvest', target='predators', d=self.predator_harvest),
            ],
        )


SYSTEM = 'lotka_volterra_with_harvesting'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    LotkaVolterraWithHarvestingSystem(prey=16.0, predators=8.0)
    .prepare()
    .simulate(horizon=np.arange(501) * 0.1, observers=[observer])
)

# %%
# Volterra's principle
# --------------------
# The cycles run around `prey = (d + predator_harvest) / b` and `predators = (r - prey_harvest) / a`. Without
# harvesting the centre is `(d / b, r / a) = (10, 10)`, with it `(18, 6)`. The harvested orbit should circle the
# shifted centre.

harvested = trajectory
unharvested = (
    LotkaVolterraWithHarvestingSystem(
        prey=16.0,
        predators=8.0,
        prey_harvest=0.0,
        predator_harvest=0.0,
    )
    .prepare()
    .simulate(horizon=np.arange(501) * 0.1)
)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(
    unharvested.get_values('prey.x'),
    unharvested.get_values('predators.x'),
    color='tab:grey',
    label='without harvesting',
)
ax.plot(10.0, 10.0, 'o', color='tab:grey')
ax.plot(harvested.get_values('prey.x'), harvested.get_values('predators.x'), color='tab:blue', label='with harvesting')
ax.plot(18.0, 6.0, 'o', color='tab:blue')
ax.set_xlabel('prey')
ax.set_ylabel('predators')
ax.set_title('Harvesting moves the centre to more prey, fewer predators')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the averages of the populations sit at the shifted
# equilibrium, and mortality decays exponentially.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


def _run(interaction, n0, until=4.0, dt=0.01):
    """Return the times and the population of one compartment under one interaction."""
    system = System(elements=[CompartmentElement('population', x=n0)], interactions=[interaction])
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return np.asarray(trajectory.times), np.asarray(trajectory.get_values('population.x'))


check_system(LotkaVolterraWithHarvestingSystem(prey=16.0, predators=8.0))

# Check Volterra's principle: the cycle averages of harvested Lotka-Volterra are its shifted equilibrium.
trajectory = _run_until(LotkaVolterraWithHarvestingSystem(), 100, dt=0.05)
np.testing.assert_allclose(trajectory.get_values('prey.x').mean(), (0.5 + 0.4) / 0.05, rtol=0.03, atol=0.0)
np.testing.assert_allclose(trajectory.get_values('predators.x').mean(), (1.0 - 0.4) / 0.1, rtol=0.03, atol=0.0)

# Check that mortality follows `n0 exp(-d t)`.
times, population = _run(MortalityInteraction('death', target='population', d=0.4), 5.0)
np.testing.assert_allclose(population, 5.0 * np.exp(-0.4 * times), rtol=1e-4)
assert '\nReferences:\n' in str(LotkaVolterraWithHarvestingSystem.__doc__)
