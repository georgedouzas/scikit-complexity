"""Define the interaction that moves the agents of a group by steps."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Annotated, ClassVar

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.errors import ValidationError
from ....core.types import Role

STEPS = ('neighbor', 'gaussian', 'levy', 'best')
SCHEDULES = ('sequential', 'random-sequential', 'member')
TIES = ('random', 'first', 'nearest')
GRID_STEPS = ('neighbor', 'best')


type Step = str | Callable[..., object]
type Cost = Callable[[AgentViewProtocol, SystemViewProtocol], None]
type Vision = float | Callable[[AgentViewProtocol, SystemViewProtocol], float]


class MovementInteraction(Interaction):
    """An interaction that moves the agents of a group by steps at every discrete step.

    The `step` says where an agent goes:

    - `'neighbor'`: a random cell or node next to its own, on a lattice or a network.
    - `'gaussian'`: its position plus a normal vector of deviation `scale`, in a continuous space.
    - `'levy'`: a random direction and a Pareto length of least value `scale` and tail `exponent`, in a continuous
      space.
    - `'best'`: the next cell with the highest `score(agent, cell, system)`, or with a `vision` the best cell along each
      direction up to that many cells, with ties broken by `ties`.
    - A function `step(agent, system)` that returns the destination, or `None` to stay.

    An agent for which `condition` holds attempts one step, or a Poisson number of mean `rate`, takes it with the
    probability `probability`, and then with the probability `accept(agent, destination, system)`. An exclusive movement
    never enters a cell held by another agent of the group. The agents move one after another by `schedule`, and every
    step charges its `cost`.

    Unlike an `UpdateLaw` on the edges of a network, which changes the space, it changes where agents stand in it.
    Choose it when agents walk, forage, or relocate.

    It appears in many fields. Sheep wander a pasture, foragers follow Lévy flights, ants climb a pheromone gradient,
    and residents move house in the segregation model of Schelling.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group whose agents move.

        step:
            The kind of step, `'neighbor'`, `'gaussian'`, `'levy'`, or `'best'`, or a function of the agent and the
            system view that returns the destination.

        probability:
            The probability that an agent takes an attempted step.

        rate:
            The mean number of attempted steps of an agent in one unit of time, or `None` for one attempt every step.

        condition:
            A function of the agent and the system view that returns whether the agent moves, or `None` for every agent.

        accept:
            A function of the agent, its destination, and the system view that returns the probability of taking the
            step, or `None` to take every step.

        exclusive:
            Whether an agent moves only to cells or nodes no other agent of the group holds.

        score:
            The function of the agent, a neighbouring cell, and the system view that the step `'best'` maximizes.

        scale:
            The standard deviation of every component of a Gaussian step, or the least length of a Lévy step.

        exponent:
            The tail exponent of the length of a Lévy step.

        cost:
            A function of the agent and the system view run for every step taken, such as one that takes the energy a
            step costs from the agent, `def pay(agent, system): agent.energy -= 1.0`, or `None`.

        vision:
            The number of cells the step `'best'` looks along every direction of a lattice, a number or a function of
            the agent and the system view, or `None` for the cells next to the agent.

        schedule:
            The order of the agents, `'sequential'`, `'random-sequential'`, or `'member'`.

        phase:
            The phase of the step the movement runs in, or `None` for the default phase.

        ties:
            The cell the step `'best'` takes among cells of equal highest score, `'random'`, `'first'`, or `'nearest'`,
            or `None` for `'random'` without a vision and `'nearest'` with one.

        params:
            The model parameters its functions read with `system.get_parameter(name)`, such as `{'upkeep': 1.0}`, or
            `None` for none.

        per_member:
            The role whose members an entry of `params` holds one value for, by the name of the entry, such as
            `{'ethics': 'target'}`, or `None` for entries of one value. A function reads the value of one agent with
            `system.get_parameter(name, agent)`.

    Raises:
        ValidationError:
            The step, the schedule, or the ties are unknown, the rate is not positive, a function is not callable, or
            the step `'best'` has no score, raised by `prepare`.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.agents import MovementInteraction
        >>> space = LatticeSpace((5, 5), metric='manhattan')
        >>> walkers = Element('walkers', values={'x': [2, 2], 'y': [2, 2]}, n_members=2, space=space)
        >>> walk = MovementInteraction('walk', target='walkers', step='neighbor')
        >>> trajectory = System(elements=[walkers], interactions=[walk], random_state=0, until=1).prepare().simulate()
        >>> [bool(abs(cell - 2).sum() == 1) for cell in trajectory.get_agents('walkers', 1).locations]
        [True, True]
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (UpdateLaw,)

    def _get_draws(self) -> bool:
        """Return whether the movement draws.

        It draws by its order, a random step, a probability or rate, or random ties.
        """
        ties = self.ties or ('random' if self.vision is None else 'nearest')
        drawn = self.step in ('neighbor', 'gaussian', 'levy') or (self.step == 'best' and ties == 'random')
        return (
            super()._get_draws() or drawn or self.probability != 1 or self.rate is not None or self.accept is not None
        )

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        step: Step = 'neighbor',
        probability: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        rate: float | None = None,
        condition: Callable[[AgentViewProtocol, SystemViewProtocol], bool] | None = None,
        accept: Callable[[AgentViewProtocol, object, SystemViewProtocol], float] | None = None,
        exclusive: bool = False,
        score: Callable[[AgentViewProtocol, object, SystemViewProtocol], float] | None = None,
        scale: Annotated[float, RealSet.open(0, oo)] = 1.0,
        exponent: Annotated[float, RealSet.open(0, oo)] = 1.5,
        cost: Cost | None = None,
        vision: Vision | None = None,
        schedule: str = 'random-sequential',
        phase: str | None = None,
        ties: str | None = None,
        params: Mapping[str, object] | None = None,
        per_member: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(label, params=params, per_member=per_member)
        self.target = target
        self.step = step
        self.probability = probability
        self.rate = rate
        self.condition = condition
        self.accept = accept
        self.exclusive = exclusive
        self.score = score
        self.scale = scale
        self.exponent = exponent
        self.cost = cost
        self.vision = vision
        self.schedule = schedule
        self.phase = phase
        self.ties = ties

    def _check_functions(self) -> None:
        """Raise an error for a condition, acceptance, score, or cost that is not callable."""
        for name, value in {
            'condition': self.condition,
            'accept': self.accept,
            'score': self.score,
            'cost': self.cost,
        }.items():
            if value is not None and not callable(value):
                error_msg = f'The {name} of {self.label!r} is {value!r}. Give a function, or None.'
                raise ValidationError(error_msg)

    def _check_space(self, space: BaseSpace | None) -> None:
        """Raise an error for a step to a neighbouring cell or node in a continuous space."""
        if isinstance(self.step, str) and self.step in GRID_STEPS:
            self._check_grid('step', self.step, space, "step='gaussian' or step='levy', or a step function")

    def _check(self) -> None:
        """Raise an error for an unknown step, a rate not positive, or a bad function.

        Raises:
            ValidationError:
                The step, the schedule, or the ties are unknown, the rate is not positive, a function is not callable,
                or the step `'best'` has no score.
        """
        super()._check()
        self._check_variant('step', self.step, STEPS, functions=True)
        if self.rate is not None and (isinstance(self.rate, bool) or not self.rate > 0):
            error_msg = f'The rate of {self.label!r} is {self.rate!r}. Give a positive number, or None.'
            raise ValidationError(error_msg)
        if self.schedule not in SCHEDULES:
            error_msg = f'Unknown schedule {self.schedule!r} of {self.label!r}. Use one of {", ".join(SCHEDULES)}.'
            raise ValidationError(error_msg)
        if self.ties is not None:
            self._check_variant('ties', self.ties, TIES)
        if self.vision is not None and not callable(self.vision) and not isinstance(self.vision, int | float):
            error_msg = f'The vision of {self.label!r} is {self.vision!r}. Give a number, a function, or None.'
            raise ValidationError(error_msg)
        if self.step == 'best' and self.score is None:
            error_msg = f'The step `best` of {self.label!r} maximizes a score. Pass `score(agent, cell, system)`.'
            raise ValidationError(error_msg)
        self._check_functions()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = self._get_movement_laws(context)

    def _count_attempts(self, system: SystemViewProtocol) -> int:
        """Return the number of steps an agent attempts in one step of time."""
        return 1 if self.rate is None else int(system.random_state.poisson(self.rate))

    def _get_cells(self, agent: AgentViewProtocol, occupied: set[object]) -> list[object]:
        """Return the cells or nodes around an agent that it may move to."""
        cells = agent.get_neighbor_cells()
        if not self.exclusive:
            return cells
        return [cell for cell in cells if cell not in occupied]

    def _get_best(
        self,
        agent: AgentViewProtocol,
        cells: list[object],
        system: SystemViewProtocol,
        distances: list[int] | None = None,
    ) -> object:
        """Return the cell of the highest score, chosen among ties by the tie rule."""
        if self.score is None or not cells:
            return None
        scores = [self.score(agent, cell, system) for cell in cells]
        ties = self.ties or ('random' if distances is None else 'nearest')
        if ties != 'nearest':
            return cells[self._pick_best(scores, ties, system)]
        values = np.asarray(scores, dtype=float)
        best = np.flatnonzero(values == values.max())
        near = np.asarray([1 if distances is None else distances[int(index)] for index in best])
        return cells[int(best[near == near.min()][0])]

    @staticmethod
    def _shift(here: tuple[int, ...], cell: tuple[int, ...], system: SystemViewProtocol) -> tuple[int, ...]:
        """Return the unit step from a cell to a neighbouring cell.

        The step goes across the wrapped edge of a torus.
        """
        shift = [b - a for a, b in zip(here, cell, strict=True)]
        if system.torus:
            sizes = [int(item) for item in system.dimensions or ()]
            shift = [d - round(d / n) * n for d, n in zip(shift, sizes, strict=True)]
        return tuple(shift)

    def _get_sight(
        self,
        agent: AgentViewProtocol,
        occupied: set[object],
        system: SystemViewProtocol,
    ) -> tuple[list[object], list[int]]:
        """Return the cells in sight of an agent along every direction of a lattice.

        Its own cell comes first, with the distances.
        """
        vision = self.vision(agent, system) if callable(self.vision) else self.vision
        reach = int(vision or 0)
        here = tuple(int(item) for item in np.atleast_1d(np.asarray(agent.location_key)))
        sizes = [int(item) for item in system.dimensions or ()]
        cells: list[object] = [agent.location_key]
        distances = [0]
        shifts = [
            self._shift(here, tuple(int(item) for item in np.atleast_1d(np.asarray(neighbor))), system)
            for neighbor in agent.get_neighbor_cells()
        ]
        for shift in sorted(shifts, key=lambda step: tuple((item == 0, -item) for item in step)):
            for distance in range(1, reach + 1):
                point = [a + distance * d for a, d in zip(here, shift, strict=True)]
                if system.torus:
                    point = [item % size for item, size in zip(point, sizes, strict=True)]
                elif any(not 0 <= item < size for item, size in zip(point, sizes, strict=True)):
                    break
                cell = tuple(point)
                if not self.exclusive or cell not in occupied:
                    cells.append(cell)
                    distances.append(distance)
        return cells, distances

    def _get_destination(self, agent: AgentViewProtocol, system: SystemViewProtocol, occupied: set[object]) -> object:
        """Return the location a step of an agent leads to, or `None` to stay."""
        rng = system.random_state
        if callable(self.step):
            return self.step(agent, system)
        if self.step == 'best' and self.vision is not None:
            cells, distances = self._get_sight(agent, occupied, system)
            return self._get_best(agent, cells, system, distances)
        if self.step in ('neighbor', 'best'):
            cells = self._get_cells(agent, occupied)
            if self.step == 'best':
                return self._get_best(agent, cells, system)
            return cells[int(rng.integers(len(cells)))] if cells else None
        position = np.asarray(agent.location, dtype=float)
        if self.step == 'gaussian':
            return position + rng.normal(0.0, self._get_parameter_value('scale', system), position.shape)
        direction = rng.normal(size=position.shape)
        length = self._get_parameter_value('scale', system) * (
            1.0 + rng.pareto(self._get_parameter_value('exponent', system))
        )
        return position + length * direction / np.linalg.norm(direction)

    def _charge(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Charge the cost of one step taken to an agent."""
        if self.cost is not None:
            self.cost(agent, system)

    def _take(self, agent: AgentViewProtocol, destination: object, occupied: set[object]) -> bool:
        """Move an agent to a destination unless an exclusive movement finds it held.

        It returns whether it moved.
        """
        if not self.exclusive:
            agent.move_to(destination)
            return True
        if destination == agent.location_key:
            return True
        if destination in occupied:
            return False
        occupied.discard(agent.location_key)
        agent.move_to(destination)
        occupied.add(agent.location_key)
        return True

    def _move(
        self,
        agent: AgentViewProtocol,
        system: SystemViewProtocol,
        probability: float,
        occupied: set[object],
    ) -> None:
        """Take the attempted steps of one agent.

        Each step has its probability and acceptance, and every step is charged.
        """
        for _ in range(self._count_attempts(system)):
            if probability < 1.0 and system.random_state.random() >= probability:
                continue
            destination = self._get_destination(agent, system, occupied)
            if destination is None:
                continue
            if self.accept is not None and system.random_state.random() >= self.accept(agent, destination, system):
                continue
            if self._take(agent, destination, occupied):
                self._charge(agent, system)

    def _move_member(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Move one agent whose condition holds, in its own activation."""
        if agent.alive and (self.condition is None or self.condition(agent, system)):
            occupied = (
                {other.location_key for other in system.get_agents(self._get_role('target'))}
                if self.exclusive
                else set()
            )
            self._move(agent, system, self._get_parameter_value('probability', system), occupied)

    def _move_all(self, system: SystemViewProtocol) -> None:
        """Move every agent of the group whose condition holds.

        They move in their order or in random order.
        """
        agents = system.get_agents(self._get_role('target'))
        occupied = {agent.location_key for agent in agents} if self.exclusive else set()
        probability = self._get_parameter_value('probability', system)
        order = (
            system.random_state.permutation(len(agents)) if self.schedule == 'random-sequential' else range(len(agents))
        )
        for index in order:
            agent = agents[int(index)]
            if agent.alive and (self.condition is None or self.condition(agent, system)):
                self._move(agent, system, probability, occupied)

    def _get_movement_laws(self, namespace: SimpleNamespace) -> list[BaseLaw]:
        """Return the rule of the movement.

        Args:
            namespace:
                The namespace of the symbols the laws can use.

        Returns:
            laws:
                The rule that moves the agents every step.
        """
        if self.schedule == 'member':
            return [UpdateLaw(self._get_member(namespace, 'target'), self._move_member, phase=self.phase)]
        return [UpdateLaw(namespace, self._move_all, phase=self.phase)]
