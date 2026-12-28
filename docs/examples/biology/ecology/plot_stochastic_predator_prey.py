"""
# Stochastic predator-prey

Prey and predators born and killed one at a time keep fluctuating around their coexistence point instead of settling
on it: demographic noise excites the damped oscillations of the deterministic system into lasting, irregular cycles.
"""

# %%
# The system runs as a jump process of single births, deaths, and kills, with a carrying capacity of the prey below the
# value that destabilizes the coexistence point. The observer saves every frame with the default blueprint, whose
# primary view is the time series of both populations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role


class PredatorPreyEventsInteraction(Interaction):
    """Births, crowding, saturating predation, and deaths of prey and predators.

    They are events of single individuals.

    Prey are born at the rate `r x` and die of crowding at the rate `r x^2 / K`. Predators kill prey at the Holling
    type II rate `a x y / (1 + a h x)`, are born at `e` times that rate, and die at the rate `m y`. In deterministic
    mode the rates drive the populations as differential equations.

    Args:
        label:
            The label of the interaction.

        prey:
            The path of the prey population `x`.

        predators:
            The path of the predator population `y`.

        r:
            The birth rate of the prey.

        K:
            The carrying capacity of the prey.

        a:
            The attack rate.

        h:
            The handling time.

        e:
            The number of predators born per prey eaten.

        m:
            The death rate of the predators.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.
    """

    def __init__(
        self,
        label: str,
        *,
        prey: Role,
        predators: Role,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        K: Annotated[float, RealSet.open(0, oo)] = 200.0,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        h: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        e: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        m: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        mode: str = 'jump',
    ) -> None:
        super().__init__(label)
        self.prey = prey
        self.predators = predators
        self.r = r
        self.K = K
        self.a = a
        self.h = h
        self.e = e
        self.m = m
        self.mode = mode

    def _get_change(self, member: SimpleNamespace, step: int, propensity: Expression) -> DynamicLaw:
        """Return the law that changes the population of a member by a step at a propensity.

        In stochastic mode the change is a jump of one individual, and otherwise a rate of the step times the
        propensity.
        """
        if self.mode == 'jump':
            return DynamicLaw(jumps={'jump': {'frequency': propensity, 'change': {member.x: step}}})
        return DynamicLaw(target=member.x, rate=step * propensity)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the five channels of births and deaths.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        prey, predators = s.get_value(self.prey), s.get_value(self.predators)
        x, y = prey.x, predators.x
        kills = s.get_value('a') * x * y / (1 + s.get_value('a') * s.get_value('h') * x)
        self.laws_ = [
            self._get_change(prey, 1, s.get_value('r') * x),
            self._get_change(prey, -1, s.get_value('r') * x**2 / s.get_value('K')),
            self._get_change(prey, -1, kills),
            self._get_change(predators, 1, s.get_value('e') * kills),
            self._get_change(predators, -1, s.get_value('m') * y),
        ]


class StochasticPredatorPreySystem(BaseSystem):
    """Prey and predators born and killed one at a time.

    The prey crowd and the predation saturates.

    The deterministic limit has the coexistence point `x = m / (a (e - m h))`. It is stable while `K < 2 x + 1 / (a h)`,
    and enriching the prey beyond that turns it into large cycles, which demographic noise drives to extinction. The
    system has the populations `prey` and `predators`.

    Args:
        prey:
            The initial number of prey.

        predators:
            The initial number of predators.

        r:
            The birth rate of the prey.

        K:
            The carrying capacity of the prey.

        a:
            The attack rate.

        h:
            The handling time.

        e:
            The number of predators born per prey eaten.

        m:
            The death rate of the predators.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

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
        - Carmichael and Hadžikadić 2019
        - Rosenzweig 1971
    """

    _topics = ('predator-prey', 'jump process', 'gillespie', 'paradox of enrichment')

    def __init__(
        self,
        *,
        prey: float = 200.0,
        predators: float = 200.0,
        r: float = 1.0,
        K: float = 600.0,
        a: float = 0.005,
        h: float = 0.5,
        e: float = 0.5,
        m: float = 0.3,
        mode: str = 'jump',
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
        self.K = K
        self.a = a
        self.h = h
        self.e = e
        self.m = m
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of prey and predators born and killed one at a time."""
        return System(
            self.label,
            components=[
                PopulationElement('prey', x=self.prey),
                PopulationElement('predators', x=self.predators),
                PredatorPreyEventsInteraction(
                    'events',
                    prey='prey',
                    predators='predators',
                    r=self.r,
                    K=self.K,
                    a=self.a,
                    h=self.h,
                    e=self.e,
                    m=self.m,
                    mode=self.mode,
                ),
            ],
        )


SYSTEM = 'stochastic_predator_prey'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    StochasticPredatorPreySystem(mode='jump', random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# Noise against the deterministic limit
# -------------------------------------
# The deterministic limit spirals into the coexistence point `x = m / (a (e - m h))`. In the phase plane the jump
# process should circle the same point without settling, its excursions as large as the first turns of the spiral.

noisy = trajectory
deterministic = StochasticPredatorPreySystem(mode='rate').prepare().simulate(horizon=np.arange(201) * 0.5)
a, e, h, m = 0.005, 0.5, 0.5, 0.3
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(noisy.get_values('prey.x'), noisy.get_values('predators.x'), linewidth=0.8, label='jump process')
ax.plot(
    deterministic.get_values('prey.x'),
    deterministic.get_values('predators.x'),
    color='black',
    label='deterministic limit',
)
ax.axvline(m / (a * (e - m * h)), color='grey', linestyle=':', label='coexistence prey')
ax.set_xlabel('prey')
ax.set_ylabel('predators')
ax.set_title('Noise sustains the cycles the deterministic system damps')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the stochastic populations fluctuate around the
# deterministic equilibrium.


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


check_system(StochasticPredatorPreySystem(mode='jump', random_state=0))

# Check that demographic noise keeps integer populations that fluctuate around the deterministic equilibrium.
trajectory = _run_until(StochasticPredatorPreySystem(), 100, dt=1.0, random_state=0)
prey = trajectory.get_values('prey.x')
assert np.array_equal(prey, np.round(prey))
np.testing.assert_allclose(prey[30:].mean(), 0.3 / (0.005 * (0.5 - 0.15)), rtol=0.25, atol=0.0)
assert '\nReferences:\n' in str(StochasticPredatorPreySystem.__doc__)
