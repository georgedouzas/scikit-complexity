"""Hierarchy systems: dominance that emerges from fights between wandering agents."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state


@runtime_checkable
class ContenderView(AgentViewProtocol, Protocol):
    """View of an agent of the Bonabeau hierarchy system, with its strength as an attribute."""

    strength: float


class ContenderElement(Element):
    """Agent of the Bonabeau system.

    It wanders on a grid and fights the agents it runs into, by the rule of `WanderInteraction`, which holds `eta` and
    `relaxation`. Every step an agent's strength relaxes by the factor `1 - relaxation`, and the agent tries to step
    into a random neighbouring cell. An attacker beats the occupant with probability `1 / (1 + exp(eta * (h_occupant -
    h_attacker)))`, the winner gains 1 and the loser loses 1, and a winning attacker swaps places with the occupant.
    Agents differ only by their strength, so the swap exchanges their strengths.

    Args:
        label:
            The label of the agent or group.

        strength:
            The initial strength `h`.

        x:
            The column of the cell of the contender on a lattice, one per contender or shared.

        y:
            The row of the cell of the contender on a lattice, one per contender or shared.

        n_members:
            The number of members, or `None` for one.

        space:
            The lattice the contenders live on, whose axes `x` and `y` make `x` and `y` their cell, or `None`.

    Examples:
        >>> from skcomplex.systems.social.organizations import ContenderElement
        >>> group = ContenderElement('contenders', n_members=10)
        >>> group.label, type(group).__name__, group.n_members
        ('contenders', 'ContenderElement', 10)
    """

    _visual = ('agents', {'color_by': 'strength'})

    def __init__(
        self,
        label: str,
        *,
        strength: object = 0.0,
        x: object = 0,
        y: object = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.strength = strength
        self.x = x
        self.y = y


class WanderInteraction(Interaction):
    """Wander and fight of the contenders of the Bonabeau system.

    Every step every contender relaxes its strength by the fraction `relaxation`, then steps into a random neighbouring
    cell, and when the cell is occupied it fights the occupant, winning with the probability
    `1 / (1 + exp(eta (s_occupant - s_agent)))`. The winner gains one unit of strength and takes the cell, and the loser
    loses one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of contenders.

        eta:
            The sensitivity of the outcome of a fight to the strength difference.

        relaxation:
            The fraction of its strength an agent loses every step.

    Examples:
        >>> from skcomplex.systems.social.organizations import WanderInteraction
        >>> WanderInteraction('wander', target='contenders').target
        'contenders'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        eta: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        relaxation: Annotated[object, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.eta = eta
        self.relaxation = relaxation

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the wander and fight of every contender as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._wander)]

    def _fight(self, agent: ContenderView, occupant: ContenderView, system: SystemView) -> None:
        """Fight the occupant of a cell and take its place on a win."""
        wins = system.random_state.random() < 1 / (
            1 + np.exp(np.clip(system.get_parameter('eta') * (occupant.strength - agent.strength), -50, 50))
        )
        if wins:
            agent.strength, occupant.strength = occupant.strength - 1, agent.strength + 1
        else:
            agent.strength, occupant.strength = agent.strength - 1, occupant.strength + 1

    def _wander(self, agent: ContenderView, system: SystemView) -> None:
        """Relax the strength, then step into a random neighbouring cell.

        An occupied cell makes the agent fight its occupant.

        Args:
            agent:
                The contender.

            system:
                The system.
        """
        agent.strength *= 1 - system.get_parameter('relaxation')
        cells = agent.get_neighbor_cells()
        cell = cells[int(system.random_state.integers(len(cells)))]
        occupants = [
            other
            for other in agent.get_neighbors()
            if isinstance(other, ContenderView)
            and tuple(np.ravel(np.asarray(other.location))) == tuple(np.ravel(np.asarray(cell)))
        ]
        if occupants:
            self._fight(agent, occupants[0], system)
            return
        agent.move_to(cell)


class BonabeauHierarchiesSystem(BaseSystem):
    """The Bonabeau system.

    A hierarchy of strengths emerges above a critical density of agents. The system has the group `contenders`.

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

    Args:
        shape:
            The number of columns and rows of the grid.

        density:
            The share of cells with an agent.

        eta:
            The sensitivity of the outcome of a fight to the strength difference.

        relaxation:
            The fraction of its strength an agent loses every step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Bonabeau, Theraulaz, and Deneubourg 1995
        - Castellano, Fortunato, and Loreto 2009

    Examples:
        >>> from skcomplex.systems.social.organizations import BonabeauHierarchiesSystem
        >>> BonabeauHierarchiesSystem(
        ...     shape=(10, 10), density=0.2, random_state=0
        ... ).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 50

    _topics = ('hierarchy', 'agents', 'grid', 'phase transition')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        density: float = 0.5,
        eta: float = 1.0,
        relaxation: float = 0.1,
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
        self.shape = shape
        self.density = density
        self.eta = eta
        self.relaxation = relaxation

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        size = int(self.shape[0] * self.shape[1] * self.density)
        cells = check_random_state(self.random_state).permutation(self.shape[0] * self.shape[1])[:size]
        contenders = ContenderElement(
            'contenders',
            x=np.asarray(cells) % self.shape[0],
            y=np.asarray(cells) // self.shape[0],
            n_members=size,
            space=LatticeSpace((self.shape[0], self.shape[1]), boundary='periodic', capacity=1),
        )
        return System(
            self.label,
            elements=[contenders],
            interactions=[WanderInteraction('wander', target='contenders', eta=self.eta, relaxation=self.relaxation)],
        )
