"""Econophysics systems: wealth exchange between agents."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import NN

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import pairs, transfer
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.enums import ScheduleKind
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable

UPDATES = (ScheduleKind.RANDOM_SEQUENTIAL.value, ScheduleKind.RANDOM_SITE.value)
PAIR = 2


class TraderView(AgentViewProtocol, Protocol):
    """Trader of the Boltzmann wealth system as its rule sees it, with its `wealth`."""

    wealth: float


class TraderElement(Element):
    """Agent of the Boltzmann wealth system.

    Its wealth in whole units changes only by gifts of one unit.

    Args:
        label:
            The label of the agent or group.

        wealth:
            The initial wealth.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import TraderElement
        >>> group = TraderElement('traders', n_members=100)
        >>> group.label, group.n_members
        ('traders', 100)
    """

    def __init__(
        self,
        label: str,
        *,
        wealth: Annotated[object, NN] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.wealth = wealth


class BoltzmannWealthSystem(BaseSystem):
    """A Boltzmann wealth exchange system where every agent starts with one unit.

    The `update`, a schedule spelled as in `ScheduleKind`, sets who gives in a step. Under `'random-sequential'`, the
    sweep and the default, every agent with any wealth gives one unit to another agent drawn at random, in a new random
    order. Under `'random-site'`, the pair exchange, a step is `n_agents` exchanges, each between a random ordered pair
    of distinct agents, the first giving one unit to the second when it has any. Both conserve the total wealth. The
    pair exchange reaches the geometric Boltzmann-Gibbs law, under which the share of agents with `w` units is
    `(1/2)^(w+1)` for the mean wealth 1, so half the agents are broke. The sweep lets every agent with wealth give once
    per step, so fewer are broke, about 0.46. The system has the group `traders` and the transfer `gifts`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of agents.

        update:
            The schedule of the exchanges, `'random-sequential'` for the sweep or `'random-site'` for the pair
            exchange.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Dragulescu and Yakovenko 2000

    Examples:
        >>> from skcomplex.systems.economics.econophysics import BoltzmannWealthSystem
        >>> BoltzmannWealthSystem(n_agents=10).prepare().system_.elements[0].n_members
        10

        The pair exchange keeps the total wealth:

        >>> system = BoltzmannWealthSystem(n_agents=10, update='random-site', random_state=0)
        >>> trajectory = system.prepare().simulate(horizon=20)
        >>> float(trajectory.get_agents('traders', 20).values['wealth'].sum())
        10.0
    """

    _horizon = 100.0

    _topics = ('wealth', 'agents', 'exchange')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        update: str = 'random-sequential',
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
        self.n_agents = n_agents
        self.update = update

    def _check(self) -> None:
        """Raise an error for an unknown update.

        Raises:
            ValidationError:
                The update is not one of `UPDATES`.
        """
        super()._check()
        if self.update not in UPDATES:
            names = ', '.join(repr(update) for update in UPDATES)
            error_msg = f'Unknown update {self.update!r} of {type(self).__name__}. Use one of {names}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        give = self._give if self.update == ScheduleKind.RANDOM_SEQUENTIAL else self._give_pairs
        gifts = Interaction('gifts', roles={'target': 'traders'}, laws=lambda s: [UpdateLaw(s, give)])
        return System(
            self.label,
            elements=[TraderElement('traders', n_members=self.n_agents)],
            interactions=[gifts],
        )

    @staticmethod
    def _give(system: SystemViewProtocol) -> None:
        """Let every trader with wealth give one unit to a random trader, in random order."""
        traders = system.get_agents('target')
        found = cast(
            list[tuple[TraderView, TraderView]],
            list(pairs(traders, traders, system.random_state, 'partners')),
        )
        for index in system.random_state.permutation(len(found)):
            giver, receiver = found[int(index)]
            if giver.alive and receiver.alive and giver.wealth > 0:
                transfer(giver, receiver, 1.0, 'wealth')

    @staticmethod
    def _give_pairs(system: SystemViewProtocol) -> None:
        """Let as many random ordered pairs of distinct traders as there are traders exchange one unit in turn."""
        traders = cast(list[TraderView], list(system.get_agents('target')))
        size = len(traders)
        if size < PAIR:
            return
        givers = system.random_state.integers(size, size=size)
        receivers = (givers + system.random_state.integers(1, size, size=size)) % size
        for giver_index, receiver_index in zip(givers, receivers, strict=True):
            giver, receiver = traders[int(giver_index)], traders[int(receiver_index)]
            if giver.alive and receiver.alive and giver.wealth > 0:
                transfer(giver, receiver, 1.0, 'wealth')
