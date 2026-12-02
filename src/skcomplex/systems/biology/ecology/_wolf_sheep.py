"""Wolves and sheep that hunt, graze, and breed on a grid of regrowing grass."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ...general.agents import BirthDeathInteraction, MovementInteraction

GROWN_SHARE = 0.5


@runtime_checkable
class GrassView(AgentViewProtocol, Protocol):
    """View of a patch of grass, with its states and parameters as attributes.

    The rules of `GrassElement` read them with checked types.
    """

    grown: float
    countdown: float
    regrowth: float


class GrassElement(Element):
    """Grass patch that regrows a fixed number of steps after it is eaten, by `GrassRegrowthInteraction`.

    Args:
        label:
            The label of the agent or group.

        grown:
            Whether the grass is grown, 1 or 0.

        countdown:
            The steps left until the grass is grown again.

        regrowth:
            The number of steps the grass takes to regrow.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the grid.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.ecology import GrassElement
        >>> GrassElement('grass', grown=1.0, n_members=4).n_members
        4
    """

    _visual = (
        'agents',
        {'color_by': 'grown', 'color_range': (0.0, 1.0), 'radius': 0.5},
    )

    def __init__(
        self,
        label: str,
        *,
        grown: Annotated[object, NN] = 1.0,
        countdown: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        regrowth: Annotated[object, RealSet.open(0, oo)] = 30.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.grown = grown
        self.countdown = countdown
        self.regrowth = regrowth


class GrassRegrowthInteraction(Interaction):
    """Regrowth of eaten grass, which counts down its steps and grows back when the countdown ends.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the grass patches.

    Examples:
        >>> from skcomplex.systems.biology.ecology import GrassRegrowthInteraction
        >>> GrassRegrowthInteraction('regrowth', target='grass').target
        'grass'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the regrowth rule of every patch.

        Args:
            context:
                The namespace of the patches.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._regrow)]

    def _regrow(self, agent: GrassView, system: SystemView) -> None:
        """Count down eaten grass and grow it back when the countdown ends.

        Args:
            agent:
                The patch.

            system:
                The system.
        """
        del system
        if agent.grown:
            return
        agent.countdown -= 1
        if agent.countdown <= 0:
            agent.grown = 1.0
            agent.countdown = agent.regrowth


@runtime_checkable
class SheepView(AgentViewProtocol, Protocol):
    """View of a sheep, with its states and parameters as attributes.

    The rules of `SheepElement` read them with checked types.
    """

    energy: float
    gain: float
    reproduction: float


class SheepElement(Element):
    """Sheep that wanders, eats grown grass, reproduces, and dies without energy.

    In its own activation, a sheep wanders to a neighbouring cell at a cost of one unit of energy, eats the grown grass
    of its cell, and dies below zero energy or gives birth with probability `reproduction`, splitting its energy with
    the lamb, by member interactions.

    Args:
        label:
            The label of the agent or group.

        energy:
            The initial energy.

        gain:
            The energy a sheep gains from grown grass.

        reproduction:
            The probability of reproducing at every step.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the grid.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.ecology import SheepElement
        >>> SheepElement('sheep', n_members=100).n_members
        100
    """

    _visual = ('agents', {'radius': 0.3})

    def __init__(
        self,
        label: str,
        *,
        energy: object = 8.0,
        gain: Annotated[object, RealSet.closed_open(0, oo)] = 4.0,
        reproduction: Annotated[object, RealSet.closed_open(0, oo)] = 0.04,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.energy = energy
        self.gain = gain
        self.reproduction = reproduction


@runtime_checkable
class WolfView(AgentViewProtocol, Protocol):
    """View of a wolf, with its states and parameters as attributes.

    The rules of `WolfElement` read them with checked types.
    """

    energy: float
    gain: float
    reproduction: float


class WolfElement(Element):
    """Wolf that wanders, eats a sheep, reproduces, and dies without energy.

    In its own activation, a wolf wanders to a neighbouring cell at a cost of one unit of energy, eats and removes one
    random sheep of its cell, and dies below zero energy or gives birth with probability `reproduction`, by member
    interactions.

    Args:
        label:
            The label of the agent or group.

        energy:
            The initial energy.

        gain:
            The energy a wolf gains from a sheep.

        reproduction:
            The probability of reproducing at every step.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the grid.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.ecology import WolfElement
        >>> WolfElement('wolves', n_members=25).n_members
        25
    """

    _visual = ('agents', {'radius': 0.35})

    def __init__(
        self,
        label: str,
        *,
        energy: object = 20.0,
        gain: Annotated[object, RealSet.closed_open(0, oo)] = 20.0,
        reproduction: Annotated[object, RealSet.closed_open(0, oo)] = 0.05,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.energy = energy
        self.gain = gain
        self.reproduction = reproduction


class WolfSheepSystem(BaseSystem):
    """The wolf and sheep predation system with one grass patch per cell.

    The system has the groups `grass`, `sheep`, and `wolves`.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        sheep:
            The initial number of sheep.

        wolves:
            The initial number of wolves.

        regrowth:
            The number of steps grass takes to regrow.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial grass state.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Wilensky 1997

    Examples:
        >>> from skcomplex.systems.biology.ecology import WolfSheepSystem
        >>> [group.label for group in WolfSheepSystem(shape=(10, 10), random_state=0).prepare().system_.elements]
        ['grass', 'sheep', 'wolves']
    """

    _topics = ('predator-prey', 'agents', 'grid')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (20, 20),
        sheep: int = 100,
        wolves: int = 25,
        regrowth: float = 30.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 100,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.sheep = sheep
        self.wolves = wolves
        self.regrowth = regrowth

    @staticmethod
    def _get_gain(food: AgentViewProtocol, animal: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the energy `gain` an animal draws from its food."""
        return float(animal.gain) if isinstance(animal, SheepView | WolfView) else 0.0

    @staticmethod
    def _is_grown(patch: AgentViewProtocol, sheep: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether the grass of a patch is grown.

        A sheep eats grown grass.
        """
        return isinstance(patch, GrassView) and bool(patch.grown)

    @staticmethod
    def _is_starved(animal: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an animal has run out of energy.

        It then dies.
        """
        return isinstance(animal, SheepView | WolfView) and animal.energy < 0

    @staticmethod
    def _get_reproduction(animal: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability `reproduction` that an animal gives birth in a step."""
        return float(animal.reproduction) if isinstance(animal, SheepView | WolfView) else 0.0

    @staticmethod
    def _pay_cost(animal: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Take the unit of energy a step costs an animal."""
        if isinstance(animal, SheepView | WolfView):
            animal.energy -= 1.0

    def _feed(self, animal: AgentViewProtocol, system: SystemViewProtocol, *, food: str, removed: bool) -> None:
        """Let an animal eat one item of its food in its cell, drawn at random among several.

        A sheep eats the grass of its cell when it is grown, which then has to grow again, and a wolf eats a sheep of
        its cell, which dies.
        """
        groups = set(system.get_groups(food))
        found = [other for other in animal.get_agents_here() if other.group in groups]
        if len(found) > 1:
            found = [found[int(index)] for index in system.random_state.permutation(len(found))[:1]]
        for item in found:
            if not (animal.alive and item.alive) or (not removed and not self._is_grown(item, animal, system)):
                continue
            if isinstance(animal, SheepView | WolfView):
                animal.energy += self._get_gain(item, animal, system)
            if removed:
                item.remove()
            elif isinstance(item, GrassView):
                item.grown -= 1.0

    def _get_animal(
        self,
        group: str,
        food: str,
        removed: bool,
    ) -> list[MovementInteraction | Interaction | BirthDeathInteraction]:
        """Return the member interactions of an animal.

        An animal wanders at a unit cost of energy, eats in its cell, and lives.
        """
        eat = partial(self._feed, food=food, removed=removed)
        eating = Interaction(
            f'{group}_eating',
            roles={'target': group},
            laws=lambda s: [UpdateLaw(s.target, eat)],
        )
        return [
            MovementInteraction(f'{group}_walk', target=group, cost=self._pay_cost, schedule='member'),
            eating,
            BirthDeathInteraction(
                f'{group}_life',
                target=group,
                death=self._is_starved,
                birth=self._get_reproduction,
                split=('energy',),
                schedule='member',
            ),
        ]

    def _prepare(self, context: None = None) -> None:
        """Set the system of the wolf and sheep predation system.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        cells = [(column, row) for column in range(self.shape[0]) for row in range(self.shape[1])]
        grown = (rng.random(len(cells)) < GROWN_SHARE).astype(float)
        countdown = np.where(grown > 0, self.regrowth, rng.uniform(0, self.regrowth, len(cells)))
        space = LatticeSpace(self.shape, boundary='periodic')
        grass = GrassElement(
            'grass',
            grown=grown,
            countdown=countdown,
            regrowth=self.regrowth,
            values={'x': [cell[0] for cell in cells], 'y': [cell[1] for cell in cells]},
            n_members=len(cells),
            space=space,
        )
        self.system_ = System(
            self.label,
            elements=[
                grass,
                SheepElement('sheep', n_members=self.sheep, space=space),
                WolfElement('wolves', n_members=self.wolves, space=space),
            ],
            interactions=[
                GrassRegrowthInteraction('regrowth', target='grass'),
                *self._get_animal('sheep', 'grass', removed=False),
                *self._get_animal('wolves', 'sheep', removed=True),
            ],
        )
