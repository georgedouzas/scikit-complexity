"""
# Food webs

Frogs and mice grow on their own, snakes eat frogs and mice, and hawks eat snakes and mice. After damped oscillations
the four species settle together at a stable equilibrium, every predator held in check by its prey and every prey by
its predators.
"""

# %%
# The example builds `FoodWebsSystem` with its default web. The observer saves every frame with the default blueprint,
# whose primary view is the time series of the four populations.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.populations import (
    LogisticGrowthInteraction,
    MortalityInteraction,
    PopulationElement,
    PredationInteraction,
)
from shared.checks import check_system
from skcomplex.core.analysis import stability
from skcomplex.core.components.interactions import BaseInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

WEB_POPULATIONS = {'frogs': 50.0, 'mice': 50.0, 'snakes': 10.0, 'hawks': 5.0}


WEB_GROWTH = {'frogs': (1.0, 100.0), 'mice': (1.2, 100.0)}


WEB_MORTALITY = {'snakes': 0.3, 'hawks': 0.2}


WEB_LINKS = (
    ('snakes', 'frogs', 0.02, 0.01),
    ('snakes', 'mice', 0.01, 0.005),
    ('hawks', 'snakes', 0.01, 0.005),
    ('hawks', 'mice', 0.002, 0.001),
)


class FoodWebsSystem(BaseSystem):
    """A food web of logistic basal species and Lotka-Volterra consumers.

    The basal species grow logistically and the consumers live on Lotka-Volterra predation.

    The default web has frogs and mice at its base, snakes that eat frogs and mice, and hawks that eat snakes and mice.
    Its four species coexist at a stable equilibrium. The system has one population per species.

    Args:
        populations:
            The initial size of every species by name, or `None` for the default web.

        growth:
            The growth rate and the carrying capacity of every basal species, or `None` for the default web.

        mortality:
            The death rate of every consumer, or `None` for the default web.

        links:
            The links `(predator, prey, a, b)`, with the attack rate `a` and the conversion rate `b`, or `None` for the
            default web.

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
        - Argun et al. 2021
        - Pimm 1982
    """

    _topics = ('food web', 'predator-prey', 'ode')

    def __init__(
        self,
        *,
        populations: Mapping[str, float] | None = None,
        growth: Mapping[str, tuple[float, float]] | None = None,
        mortality: Mapping[str, float] | None = None,
        links: Sequence[tuple[str, str, float, float]] | None = None,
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
        self.populations = populations
        self.growth = growth
        self.mortality = mortality
        self.links = links

    def _build_system(self) -> System:
        """Return the system of a food web."""
        populations = self.populations
        growth = self.growth
        mortality = self.mortality
        links = self.links
        populations = WEB_POPULATIONS if populations is None else populations
        growth = WEB_GROWTH if growth is None else growth
        mortality = WEB_MORTALITY if mortality is None else mortality
        links = WEB_LINKS if links is None else links
        interactions: list[BaseInteraction] = [
            LogisticGrowthInteraction(f'growth_{name}', target=name, r=r, K=K) for name, (r, K) in growth.items()
        ]
        interactions += [MortalityInteraction(f'death_{name}', target=name, d=d) for name, d in mortality.items()]
        interactions += [
            PredationInteraction(f'{predator}_eat_{prey}', predator=predator, prey=prey, a=a, b=b)
            for predator, prey, a, b in links
        ]
        return System(
            self.label,
            elements=[PopulationElement(name, x=n) for name, n in populations.items()],
            interactions=interactions,
        )


SYSTEM = 'food_webs'

system = FoodWebsSystem().prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.5)

# %%
# Stability of the equilibrium
# ----------------------------
# The equilibrium is stable when every eigenvalue of the Jacobian there has a negative real part. Evaluating the
# Jacobian at the final state, all four eigenvalues should lie in the left half-plane, and their imaginary parts give
# the damped oscillations of the approach.

species = ['frogs', 'mice', 'snakes', 'hawks']
final = {f'{name}.x': trajectory.get_values(f'{name}.x')[-1] for name in species}
result = stability(system, kind_params={'points': [final]})
eigenvalues = np.asarray(result.eigenvalues[0], dtype=complex)
fig, (series, spectrum) = plt.subplots(1, 2, figsize=(11, 4))
for name in species:
    series.plot(trajectory.times, trajectory.get_values(f'{name}.x'), label=name)
series.set_xlabel('time')
series.set_ylabel('population')
series.set_title('Four species settle together')
series.legend()
spectrum.plot(eigenvalues.real, eigenvalues.imag, 'o', markersize=8)
spectrum.axvline(0, color='black', linestyle='--')
spectrum.set_xlabel('real part')
spectrum.set_ylabel('imaginary part')
spectrum.set_title(f'Largest real part {eigenvalues.real.max():.3f}: {result.classifications[0]}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the four species of the food web coexist at a stable
# equilibrium.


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


check_system(FoodWebsSystem())

# Check that the four species of the default food web coexist at a stable equilibrium.
trajectory = _run_until(FoodWebsSystem(), 400, dt=1.0)
final = [trajectory.get_values(f'{name}.x')[-1] for name in ('frogs', 'mice', 'snakes', 'hawks')]
assert min(final) > 10
np.testing.assert_allclose(
    trajectory.get_values('snakes.x')[-1],
    trajectory.get_values('snakes.x')[-20],
    rtol=0.001,
    atol=0.0,
)
assert '\nReferences:\n' in str(FoodWebsSystem.__doc__)
