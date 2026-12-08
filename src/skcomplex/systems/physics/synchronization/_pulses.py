"""Pulse coupling systems.

The module covers Winfree oscillators and Mirollo-Strogatz integrate-and-fire oscillators.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import cos, oo, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import EventLaw, RateLaw
from ....core.components.laws.utils import reduction, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from ..common.oscillators import order_parameter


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

    Examples:
        >>> from skcomplex.systems.physics.synchronization import IntegrateAndFireOscillatorElement
        >>> IntegrateAndFireOscillatorElement('oscillators', x=[0.1, 0.5], n_members=2).n_members
        2
    """

    def __init__(self, label: str, *, x: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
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

    Examples:
        >>> from skcomplex.systems.physics.synchronization import ChargingInteraction
        >>> ChargingInteraction('charging', target='oscillators', S=3.0).S
        3.0
    """

    _law_classes = (RateLaw,)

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
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = context.target.x
        self.laws_ = [RateLaw(x.diff(context.t), context.S - context.gamma * x)]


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

    Examples:
        >>> from skcomplex.systems.physics.synchronization import PulseFiringInteraction
        >>> PulseFiringInteraction('fire', target='oscillators', epsilon=0.2).epsilon
        0.2
    """

    _law_classes = (EventLaw,)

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
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, epsilon = context.target.x, context.epsilon
        reset = where(x >= reduction(x, kind='max'), 0, where(x + epsilon >= 1, 0, x + epsilon))
        self.laws_ = [EventLaw(reduction(x, kind='max') - 1, {x: reset}, direction=1, label=self.label)]


class WinfreeMeanFieldInteraction(Interaction):
    """Winfree dynamics `theta_i' = omega_i + K mean_j P(theta_j) R(theta_i)`.

    The mean runs over every member `j` of the group.

    The phases turn at the natural frequencies `omega` of the members, and the influence `P(theta) = 1 + cos(theta)`
    that an oscillator sends and the sensitivity `R(theta) = -sin(theta)` with which it responds make every
    oscillator respond to the mean influence of the group, as crickets that chirp or cells of a heart that beat.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of oscillators, with the phases `theta`.

        K:
            The coupling strength.

        omega:
            The natural frequency of every oscillator, or one number for all.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import WinfreeMeanFieldInteraction
        >>> WinfreeMeanFieldInteraction('coupling', target='oscillators', K=2.0).K
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: float = 1.0,
        omega: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.K = K
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        oscillator = context.target
        theta = oscillator.theta
        response = reduction(context.K * (1 + cos(oscillator.other.theta)) * -sin(theta)) / reduction(1, kind='count')
        self.laws_ = [RateLaw(theta.diff(context.t), context.omega + response)]


class WinfreeSystem(BaseSystem):
    """The Winfree system.

    The system follows `theta_i' = omega_i + (K / N) sum_j P(theta_j) R(theta_i)`, with the sum over all `j`.

    The influence `P(theta) = 1 + cos(theta)` and the sensitivity `R(theta) = -sin(theta)` make every oscillator respond
    to the mean influence of the population, which every oscillator reads as a group mean. The natural frequencies are
    spread evenly over `[1 - spread, 1 + spread]`. Weak coupling leaves the oscillators incoherent, moderate coupling
    locks them to one frequency, and strong coupling stops them, which is oscillator death. The system has the phases
    `oscillators.theta` and the order parameter `order`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        n_oscillators:
            The number of oscillators.

        K:
            The coupling strength.

        spread:
            The half width of the interval of natural frequencies around 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial phases.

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
        - Winfree 1967
        - Ariaratnam and Strogatz 2001
        - Bick et al. 2020

    Examples:
        >>> from skcomplex.systems.physics.synchronization import WinfreeSystem
        >>> len(WinfreeSystem(n_oscillators=5).prepare().system_.interactions)
        1
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('synchronization', 'oscillators', 'phase', 'oscillator death')

    def __init__(
        self,
        *,
        n_oscillators: int = 50,
        K: float = 0.5,
        spread: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = tuple(order_parameter('order', 'oscillators')),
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
        self.K = K
        self.spread = spread

    def _build_system(self) -> System:
        """Return the system of Winfree oscillators."""
        theta = check_random_state(self.random_state).uniform(0, 2 * np.pi, self.n_oscillators)
        omega = np.linspace(1 - self.spread, 1 + self.spread, self.n_oscillators)
        return System(
            self.label,
            elements=[Element('oscillators', values={'theta': theta}, n_members=self.n_oscillators)],
            interactions=[WinfreeMeanFieldInteraction('coupling', target='oscillators', K=self.K, omega=omega)],
        )


class MirolloStrogatzSystem(BaseSystem):
    """Integrate-and-fire oscillators coupled by pulses.

    The oscillators end up firing in unison.

    Every oscillator of the group charges as `x' = S - gamma x`, a concave rise, and fires when it reaches 1. Firing is
    an event whose guard is the group maximum of the charges, and it resets the most charged oscillators to 0 and lifts
    every other one by `epsilon`. An oscillator lifted to 1 fires at the same instant and is absorbed into the group
    that fired, so the groups merge until all oscillators fire together. The system has the charges `oscillators.x` of
    the group members and the firings as `fire` events.

    `simulate()` runs to time 20 in frames 0.1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.physics.synchronization import MirolloStrogatzSystem
        >>> MirolloStrogatzSystem(n_oscillators=3).prepare().system_.elements[0].n_members
        3
    """

    _horizon = np.arange(201) * 0.1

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
            elements=[IntegrateAndFireOscillatorElement('oscillators', x=charges, n_members=self.n_oscillators)],
            interactions=[
                ChargingInteraction('charging', target='oscillators', S=self.S, gamma=self.gamma),
                PulseFiringInteraction('fire', target='oscillators', epsilon=self.epsilon),
            ],
        )
