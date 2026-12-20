"""
# Lotka-Volterra

The prey and predator populations cycle out of phase: every peak of the prey is followed by a peak of the predators,
which then collapse until the prey recover, and the cycle repeats with the same amplitude.
"""

# %%
# The example builds `LotkaVolterraSystem`, with initial populations away from the equilibrium of four prey and 2.75
# predators, and simulates it for five cycles. The observer saves every second frame of the run with the default
# blueprint, whose primary view is one time series view of both populations.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.populations import (
    ExponentialGrowthInteraction,
    LogisticGrowthInteraction,
    MortalityInteraction,
    PopulationElement,
    PredationInteraction,
)
from shared.checks import check_system
from skcomplex.core.components.interactions import BaseInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class LotkaVolterraSystem(BaseSystem):
    """Prey and predators whose populations oscillate through predation.

    The system has the populations `prey` and `predators`.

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

        K:
            The carrying capacity of the prey, or `None` for exponential growth of the prey.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Lotka 1925
        - Volterra 1926
    """

    _topics = ('predator-prey', 'ode', 'oscillation')

    def __init__(
        self,
        *,
        prey: float = 40.0,
        predators: float = 9.0,
        r: float = 1.1,
        a: float = 0.4,
        b: float = 0.1,
        d: float = 0.4,
        K: float | None = None,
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
        self.K = K

    def _build_system(self) -> System:
        """Return the system of prey and predators whose populations oscillate.

        Their populations oscillate through predation.
        """
        growth: BaseInteraction = (
            ExponentialGrowthInteraction('growth', target='prey', r=self.r)
            if self.K is None
            else LogisticGrowthInteraction('growth', target='prey', r=self.r, K=self.K)
        )
        return System(
            self.label,
            elements=[PopulationElement('prey', x=self.prey), PopulationElement('predators', x=self.predators)],
            interactions=[
                growth,
                PredationInteraction('predation', predator='predators', prey='prey', a=self.a, b=self.b),
                MortalityInteraction('death', target='predators', d=self.d),
            ],
        )


SYSTEM = 'lotka_volterra'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    LotkaVolterraSystem(prey=10.0, predators=5.0).prepare().simulate(horizon=np.arange(501) * 0.1, observers=[observer])
)

# %%
# Phase portrait and the conserved quantity
# -----------------------------------------
# The system `dx/dt = r x - a x y`, `dy/dt = b x y - d y` conserves `V = b x - d ln x + a y - r ln y`. The trajectory
# should be one closed orbit around the equilibrium `(d / b, r / a)`, and `V` should stay constant up to the error
# of the solver.

prey, predators = trajectory.get_values('prey.x'), trajectory.get_values('predators.x')
r, a, b, d = 1.1, 0.4, 0.1, 0.4
conserved = b * prey - d * np.log(prey) + a * predators - r * np.log(predators)
fig, (orbit, drift) = plt.subplots(1, 2, figsize=(10, 4))
orbit.plot(prey, predators)
orbit.plot(d / b, r / a, 'o', color='black', label='equilibrium')
orbit.set_xlabel('prey')
orbit.set_ylabel('predators')
orbit.set_title('Phase portrait: one closed orbit')
orbit.legend()
drift.plot(trajectory.times, (conserved - conserved[0]) / abs(conserved[0]))
drift.set_xlabel('time')
drift.set_ylabel('relative change of V')
drift.set_title('The conserved quantity stays constant')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the conserved quantity drifts by less than 0.1 percent, the
# system runs like the same system built from its components, and predators and prey cycle.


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


check_system(LotkaVolterraSystem(prey=10.0, predators=5.0))
assert np.max(np.abs(conserved - conserved[0])) < 1e-3 * abs(conserved[0])

# Check that a system class runs like the same system built from its components.
built = System(
    elements=[PopulationElement('prey', x=40.0), PopulationElement('predators', x=9.0)],
    interactions=[
        ExponentialGrowthInteraction('growth', target='prey', r=1.1),
        PredationInteraction('predation', predator='predators', prey='prey', a=0.2, b=0.1),
        MortalityInteraction('death', target='predators', d=0.4),
    ],
)
first = LotkaVolterraSystem(a=0.2).prepare().system_.prepare().simulate(horizon=_horizon(5, 0.1)).states
second = built.prepare().simulate(horizon=_horizon(5, 0.1)).states
assert np.array_equal(first, second)

# Check that the Lotka-Volterra system created with a predation rate oscillates around its center.
trajectory = _run_until(LotkaVolterraSystem(a=0.2), 50, dt=0.1)
assert trajectory.get_values('prey.x').min() < 0.4 / 0.1 < trajectory.get_values('prey.x').max()

# Check that predators and prey cycle without dying out.
system = System(
    elements=[PopulationElement('rabbits', x=40), PopulationElement('foxes', x=9)],
    interactions=[
        LogisticGrowthInteraction('growth', target='rabbits', r=1.1, K=1e6),
        PredationInteraction('hunt', predator='foxes', prey='rabbits', a=0.4, b=0.1),
        MortalityInteraction('death', target='foxes', d=0.4),
    ],
)
trajectory = system.prepare().simulate(horizon=_horizon(50, 0.1))
rabbits = trajectory.get_values('rabbits.x')
assert rabbits.min() > 0
assert rabbits.max() > 2 * rabbits.min()
