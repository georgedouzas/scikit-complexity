"""
# Mirollo-Strogatz

Fireflies that flash when charged and nudge the others at every flash end up flashing in unison: each flash pushes the
nearly charged oscillators over the threshold, they join the group that fired, and the groups merge until one remains.
"""

# %%
# Five oscillators charge as `x' = S - gamma x` from random levels and fire at 1, kicking the others up by
# `ε = 0.1`. The default blueprint shows the five charges, whose sawtooth curves merge one by one into a single tooth.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state


class IntegrateAndFireOscillatorElement(Element):
    """Integrate-and-fire oscillator with the charge `x`, alone or in a group of `n_members` members.

    `ChargingInteraction` charges the oscillator and `PulseFiringInteraction` fires it at 1.

    Args:
        label:
            The label of the oscillator or the group.

        x:
            The initial charge, or one charge per member.

        n_members:
            The number of members of the group, or `None` for one oscillator.
    """

    def __init__(self, label: str, *, x: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x


class ChargingInteraction(Interaction):
    """Leaky charging `x' = S - gamma x` towards the level `S / gamma`.

    It charges a capacitor through a resistor, the membrane of a neuron, or the clock of a firefly.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator or the group whose charge `x` rises.

        S:
            The charging input.

        gamma:
            The leak rate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        S: Annotated[float, RealSet.open(0, oo)] = 2.0,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.S = S
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the charge of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(
                target=x.diff(context.get_value('time')),
                rate=context.get_value('S') - context.get_value('gamma') * x,
            ),
        ]


class PulseFiringInteraction(Interaction):
    """Firing of a group of integrate-and-fire oscillators when the most charged one reaches 1.

    The firing resets the most charged oscillators to 0 and lifts every other one by the pulse `epsilon`. An oscillator
    lifted to 1 fires at the same instant and resets to 0 with the others, as fireflies that flash together or
    pacemaker cells of a heart.

    Args:
        label:
            The label of the interaction, which also names the firings in the trajectory.

        target:
            The path of the group of oscillators.

        epsilon:
            The strength of a pulse.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the firing of the group as an event at the crossing of 1 by its largest charge.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, epsilon = context.get_value(f'{self.target}.x'), context.get_value('epsilon')
        reset = where(x >= reduction(x, kind='max'), 0, where(x + epsilon >= 1, 0, x + epsilon))
        self.laws_ = [
            DynamicLaw(
                events={self.label: {'when': reduction(x, kind='max') - 1, 'reset': {x: reset}, 'direction': 1}},
            ),
        ]


class MirolloStrogatzSystem(BaseSystem):
    """Integrate-and-fire oscillators coupled by pulses.

    The oscillators end up firing in unison.

    Every oscillator of the group charges as `x' = S - gamma x`, a concave rise, and fires when it reaches 1. Firing is
    an event whose guard is the group maximum of the charges, and it resets the most charged oscillators to 0 and lifts
    every other one by `epsilon`. An oscillator lifted to 1 fires at the same instant and is absorbed into the group
    that fired, so the groups merge until all oscillators fire together. The system has the charges `oscillators.x` of
    the group members and the firings as `fire` events.

    Args:
        n_oscillators:
            The number of oscillators.

        S:
            The charging input.

        gamma:
            The leak rate, below `S` so that the oscillators fire.

        epsilon:
            The strength of a pulse.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial charges.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Mirollo and Strogatz 1990
        - Arenas et al. 2008
    """

    _topics = ('synchronization', 'events', 'pulse coupling', 'integrate and fire')

    def __init__(
        self,
        *,
        n_oscillators: int = 5,
        S: float = 2.0,
        gamma: float = 1.0,
        epsilon: float = 0.1,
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
        self.n_oscillators = n_oscillators
        self.S = S
        self.gamma = gamma
        self.epsilon = epsilon

    def _build_system(self) -> System:
        """Return the system of integrate-and-fire oscillators coupled by pulses."""
        charges = check_random_state(self.random_state).uniform(0.0, 1.0, self.n_oscillators)
        return System(
            self.label,
            components=[
                IntegrateAndFireOscillatorElement('oscillators', x=charges, n_members=self.n_oscillators),
                ChargingInteraction('charging', target='oscillators', S=self.S, gamma=self.gamma),
                PulseFiringInteraction('fire', target='oscillators', epsilon=self.epsilon),
            ],
        )


SYSTEM = 'mirollo_strogatz'

system = MirolloStrogatzSystem(n_oscillators=5, S=2.0, gamma=1.0, epsilon=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# Absorption into ever fewer groups
# ---------------------------------
# Oscillators that fire together keep equal charges forever, so the number of distinct charges counts the groups. For
# a larger population the count should only ever fall, step by step at absorptions, down to one group firing in sync.

fig, ax = plt.subplots(figsize=(6, 4))
for seed in range(3):
    run = MirolloStrogatzSystem(n_oscillators=30, epsilon=0.1, random_state=seed).prepare().simulate(horizon=60)
    charges = np.asarray(run.get_values('oscillators.x'))
    groups = [len(np.unique(np.round(frame, 6))) for frame in charges]
    ax.step(run.times, groups, where='post', label=f'seed {seed}')
ax.set_xlabel('time')
ax.set_ylabel('number of groups')
ax.set_title('30 pulse-coupled oscillators merge into one group')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the integrate-and-fire oscillators, members of one
# group, end up firing in unison.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(MirolloStrogatzSystem(n_oscillators=5, S=2.0, gamma=1.0, epsilon=0.1, random_state=0))
built = MirolloStrogatzSystem(n_oscillators=6, random_state=0).prepare().system_
assert built.components[0].n_members == 6
run = _run(built, 30.0, 0.1, solver=ScipyODESolver())
charges = _series(run, 'oscillators.x')[0]
assert np.ptp(charges[-1]) < 1e-9
assert np.ptp(charges[0]) > 0.1
assert {event.label for event in run.events} == {'fire'}
