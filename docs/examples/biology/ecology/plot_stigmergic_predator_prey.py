"""
# Stigmergic predator-prey

Plants, prey, and predators share a grid. Animals mark their happiness and distress on the ground, and the marks of
their own kind draw them to good places and away from bad ones. The prey graze the plants bare and boom, then starve,
while the predators grow on the prey and decline after them.
"""

# %%
# The example builds `StigmergicPredatorPreySystem` with 300 plants, 120 prey, and 20 predators on a 30 by 30 grid. The
# observer saves every step with the default blueprint, whose primary view is the image of the marks.

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Annotated, ClassVar, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.stigmergy import EvaporationInteraction
from shared.checks import check_system, expect_error
from shared.general.agents import BirthDeathInteraction, MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

PLANTS = 'plants'


PREY = 'prey'


MARKS = 'ground/marks'


PREDATORS = 'predators'


EMOTIONS = ('prey_happiness', 'prey_fear', 'predator_happiness', 'predator_anger')


class EmotionMarksElement(Element):
    """Marks of one cell, the emotions of prey and predators.

    They are the happiness and fear of prey and the happiness and anger of predators.

    Animals with emotions leave their feelings in the cell they stand on, and the marks evaporate at the rate `decay`
    of the system, which adds an evaporation of every mark.

    Args:
        label:
            The label of the element or the lattice field.

        prey_happiness:
            The initial happiness left by prey.

        prey_fear:
            The initial fear left by prey.

        predator_happiness:
            The initial happiness left by predators.

        predator_anger:
            The initial anger left by predators.

        space:
            The lattice with one cell of marks per site, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        prey_happiness: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        prey_fear: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        predator_happiness: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        predator_anger: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.prey_happiness = prey_happiness
        self.prey_fear = prey_fear
        self.predator_happiness = predator_happiness
        self.predator_anger = predator_anger


@runtime_checkable
class ForagerView(AgentViewProtocol, Protocol):
    """View of a forager or a predator, with its states as attributes.

    The rules of `ForagerElement` read them with checked types.
    """

    age: float
    hunger: float
    happiness: float
    distress: float
    experience: float


class ForagerElement(Element):
    """Animal that hunts its food guided by emotions, and breeds.

    The emotions are its own and those its kind left on the ground.

    Every step the animal ages and grows hungry, and starves when its hunger passes `starvation`. It moves to the
    neighbouring cell, empty or holding food, of highest preference: 1 for food, plus, with emotions, the happiness
    marked there minus its own and its own distress minus the distress marked there. It eats food it moves onto.
    Its emotions follow `E' = (1 - memory) (X + communication C) + memory E`, with the experience `X` of the step and
    the mean emotion `C` marked around it, and it marks its cell with them. An animal of age `maturity` breeds into an
    empty neighbouring cell with the probability `reproduction`, which happiness raises and distress lowers, and its
    offspring shares its hunger, so a lineage starves together when its food is gone. Subclasses name their food and
    the marks they read, and the system adds the ageing, the hunger, the starvation, the experience of distress, the
    move, the meal, the emotions, the marks, and the breeding as member interactions, which hold the parameters.

    Args:
        label:
            The label of the agent or group.

        age:
            The steps since the animal last bred.

        hunger:
            The steps since the animal last ate.

        happiness:
            The happiness, which eating raises.

        distress:
            The fear or anger.

        experience:
            The distress the animal experienced in the step, before it moved.

        values:
            Further values by name, such as the cells `x` and `y` of the animals.

        n_members:
            The number of animals, or `None` for one.

        space:
            The grid the animals live on, or `None`.
    """

    _visual = ('agents', {'color_by': 'happiness', 'radius': 0.35})

    def __init__(
        self,
        label: str,
        *,
        age: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        hunger: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        happiness: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        distress: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        experience: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.age = age
        self.hunger = hunger
        self.happiness = happiness
        self.distress = distress
        self.experience = experience

    _food: ClassVar[str] = PLANTS
    _happiness_mark: ClassVar[str] = 'prey_happiness'
    _distress_mark: ClassVar[str] = 'prey_fear'


class StigmergicPredatorElement(ForagerElement):
    """Predator that eats prey and grows angry with hunger.

    Args:
        label:
            The label of the agent or group.

        age:
            The steps since the animal last bred.

        hunger:
            The steps since the animal last ate.

        happiness:
            The happiness, which eating raises.

        distress:
            The anger, which hunger raises.

        experience:
            The distress the animal experienced in the step, before it moved.

        values:
            Further values by name, such as the cells `x` and `y` of the animals.

        size:
            The number of animals, or `None` for one.

        space:
            The grid the animals live on, or `None`.
    """

    _visual = ('agents', {'color_by': 'distress', 'radius': 0.45})

    _food: ClassVar[str] = PREY
    _happiness_mark: ClassVar[str] = 'predator_happiness'
    _distress_mark: ClassVar[str] = 'predator_anger'


class StigmergicPreyElement(ForagerElement):
    """Prey that eats plants and fears the predators around it.

    Args:
        label:
            The label of the agent or group.

        age:
            The steps since the animal last bred.

        hunger:
            The steps since the animal last ate.

        happiness:
            The happiness, which eating raises.

        distress:
            The fear, which predators around it raise.

        experience:
            The distress the animal experienced in the step, before it moved.

        values:
            Further values by name, such as the cells `x` and `y` of the animals.

        size:
            The number of animals, or `None` for one.

        space:
            The grid the animals live on, or `None`.
    """


@runtime_checkable
class PlantView(AgentViewProtocol, Protocol):
    """View of a plant, with its state as an attribute.

    The rules of `PlantElement` read it with a checked type.
    """

    age: float


class PlantElement(Element):
    """Plant that spreads into an empty neighbouring cell whenever it reaches the age `maturity` of its spreading.

    The system adds the ageing and the spreading as member interactions, and a plant that spreads starts its age anew.

    Args:
        label:
            The label of the agent or group.

        age:
            The steps since the plant last spread.

        values:
            Further values by name, such as the cells `x` and `y` of the plants.

        n_members:
            The number of plants, or `None` for one.

        space:
            The grid the plants live on, or `None`.
    """

    _visual = ('agents', {'radius': 0.25})

    def __init__(
        self,
        label: str,
        *,
        age: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.age = age


class StigmergicPredatorPreySystem(BaseSystem):
    """Plants, prey, and predators on a grid.

    The animals share emotions through decaying marks.

    Every cell holds at most one organism. Prey eat plants and fear predators, and predators eat prey and grow angry
    with hunger. Happiness draws animals of the same kind towards the cells where it was marked and distress drives them
    away, a trail stigmergy of emotions that the cellular automaton of Olsen in Carmichael and Hadžikadić (2019) uses to
    study cooperation within each species. The system has the groups `life/plants`, `life/prey`, and `life/predators`,
    and the marks `ground/marks`.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        plants:
            The initial number of plants.

        prey:
            The initial number of prey.

        predators:
            The initial number of predators.

        emotions:
            Whether emotions guide the animals.

        decay:
            The rate at which the marks decay.

        plant_maturity:
            The age at which a plant spreads.

        prey_maturity:
            The age at which a prey can breed.

        prey_reproduction:
            The probability that a mature prey breeds without emotions.

        prey_starvation:
            The hunger at which a prey dies.

        predator_maturity:
            The age at which a predator can breed.

        predator_reproduction:
            The probability that a mature predator breeds without emotions.

        predator_starvation:
            The hunger at which a predator dies.

        memory:
            The share of its previous emotion that an animal keeps.

        communication:
            The weight of the emotions marked around an animal.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial cells.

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
        - Olsen 2019
    """

    _topics = ('predator-prey', 'agents', 'stigmergy', 'emotions', 'co-simulation')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (30, 30),
        plants: int = 300,
        prey: int = 120,
        predators: int = 20,
        emotions: bool = True,
        decay: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        plant_maturity: Annotated[float, RealSet.open(0, oo)] = 4.0,
        prey_maturity: Annotated[float, RealSet.open(0, oo)] = 3.0,
        prey_reproduction: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        prey_starvation: Annotated[float, RealSet.open(0, oo)] = 10.0,
        predator_maturity: Annotated[float, RealSet.open(0, oo)] = 20.0,
        predator_reproduction: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        predator_starvation: Annotated[float, RealSet.open(0, oo)] = 8.0,
        memory: Annotated[float, RealSet.closed(0, 1)] = 0.3,
        communication: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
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
        self.plants = plants
        self.prey = prey
        self.predators = predators
        self.emotions = emotions
        self.decay = decay
        self.plant_maturity = plant_maturity
        self.prey_maturity = prey_maturity
        self.prey_reproduction = prey_reproduction
        self.prey_starvation = prey_starvation
        self.predator_maturity = predator_maturity
        self.predator_reproduction = predator_reproduction
        self.predator_starvation = predator_starvation
        self.memory = memory
        self.communication = communication

    @staticmethod
    def _get_kind(agent: AgentViewProtocol) -> str:
        """Return the label of an agent's group, without the path of its system."""
        return agent.group.rpartition('/')[2]

    @staticmethod
    def _get_occupants(agent: AgentViewProtocol) -> dict[object, AgentViewProtocol]:
        """Return the agents around an agent by their cell."""
        return {other.location: other for other in agent.get_neighbors()}

    def _get_empty_cells(self, agent: AgentViewProtocol) -> list[object]:
        """Return the neighbouring cells of an agent that no agent occupies."""
        occupied = self._get_occupants(agent)
        return [cell for cell in agent.get_neighbor_cells() if cell not in occupied]

    def _get_empty_cell(self, agent: AgentViewProtocol | None, system: SystemViewProtocol) -> object:
        """Return a random empty neighbouring cell of a parent, or `None`.

        It is `None` when there is none.
        """
        cells = [] if agent is None else self._get_empty_cells(agent)
        return cells[int(system.random_state.integers(len(cells)))] if cells else None

    @staticmethod
    def _get_one(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return one, the step of the age and the hunger of an organism.

        The age and the hunger grow by it.
        """
        del agent, system
        return 1.0

    def _spreads(self, plant: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether a plant of age `maturity` has an empty neighbouring cell to spread into."""
        mature = isinstance(plant, PlantView) and plant.age >= system.get_parameter('maturity')
        return mature and bool(self._get_empty_cells(plant))

    @staticmethod
    def _starves(animal: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether the hunger of an animal passes `starvation`.

        The animal then dies.
        """
        return isinstance(animal, ForagerView) and animal.hunger > system.get_parameter('starvation')

    def _get_fear(self, prey: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the number of predators around a prey, its experience of fear."""
        del system
        return float(sum(self._get_kind(other) == PREDATORS for other in self._get_occupants(prey).values()))

    @staticmethod
    def _get_anger(predator: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the anger of a predator, its hunger as a share of its `starvation`."""
        if not isinstance(predator, ForagerView):
            return 0.0
        return float(predator.hunger / system.get_parameter('starvation'))

    def _get_preference(
        self,
        animal: ForagerView,
        system: SystemViewProtocol,
        cell: object,
        occupant: AgentViewProtocol | None,
        marks: tuple[str, str, str],
    ) -> float:
        """Return the preference of an animal for a neighbouring cell.

        It depends on its food and the marks it reads.
        """
        food, happiness_mark, distress_mark = marks
        meal = 1.0 if occupant is not None and self._get_kind(occupant) == food else 0.0
        if not system.get_parameter('emotions'):
            return meal
        happiness = system.get_field(f'{MARKS}.{happiness_mark}', cell) - animal.happiness
        distress = system.get_field(f'{MARKS}.{distress_mark}', cell) - animal.distress
        return meal + happiness - distress

    def _get_preferred(
        self,
        animal: AgentViewProtocol,
        system: SystemViewProtocol,
        marks: tuple[str, str, str],
    ) -> object:
        """Return the empty or food cell around an animal of highest preference.

        The choice has a little noise, and it is `None` when there is no such cell.
        """
        if not isinstance(animal, ForagerView):
            return None
        occupants = self._get_occupants(animal)
        options = [
            (cell, occupants.get(cell))
            for cell in animal.get_neighbor_cells()
            if cell not in occupants or self._get_kind(occupants[cell]) == marks[0]
        ]
        if not options:
            return None
        noise = system.random_state.random(len(options)) * 1e-3
        scores = [self._get_preference(animal, system, cell, occupant, marks) for cell, occupant in options]
        return options[int(np.argmax(np.asarray(scores) + noise))][0]

    @staticmethod
    def _get_fed(food: AgentViewProtocol, animal: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return minus the hunger of an animal.

        A meal clears the hunger.
        """
        del food, system
        return -float(animal.hunger) if isinstance(animal, ForagerView) else 0.0

    @staticmethod
    def _get_marked(animal: ForagerView, system: SystemViewProtocol, mark: str) -> float:
        """Return the mean of a mark over the cells around an animal."""
        return float(np.mean([system.get_field(f'{MARKS}.{mark}', cell) for cell in animal.get_neighbor_cells()]))

    def _get_happiness(self, animal: AgentViewProtocol, system: SystemViewProtocol, mark: str) -> float:
        """Return the next happiness of an animal.

        It comes from a meal in the step and the happiness marked around it.
        """
        if not isinstance(animal, ForagerView):
            return 0.0
        if not system.get_parameter('emotions'):
            return float(animal.happiness)
        ate = float(animal.hunger == 0)
        keep, share = system.get_parameter('memory'), system.get_parameter('communication')
        return (1 - keep) * (ate + share * self._get_marked(animal, system, mark)) + keep * animal.happiness

    def _get_distress(self, animal: AgentViewProtocol, system: SystemViewProtocol, mark: str) -> float:
        """Return the next distress of an animal.

        It comes from its experience of the step and the distress marked around it.
        """
        if not isinstance(animal, ForagerView):
            return 0.0
        if not system.get_parameter('emotions'):
            return float(animal.distress)
        keep, share = system.get_parameter('memory'), system.get_parameter('communication')
        return (1 - keep) * (
            animal.experience + share * self._get_marked(animal, system, mark)
        ) + keep * animal.distress

    @staticmethod
    def _feels(animal: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> bool:
        """Return whether emotions guide an animal.

        An animal guided by emotions marks its cell.
        """
        del cell
        return isinstance(animal, ForagerView) and bool(system.get_parameter('emotions'))

    @staticmethod
    def _get_marked_happiness(animal: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> float:
        """Return the happiness an animal marks its cell with."""
        del cell, system
        return float(animal.happiness) if isinstance(animal, ForagerView) else 0.0

    @staticmethod
    def _get_marked_distress(animal: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> float:
        """Return the distress an animal marks its cell with."""
        del cell, system
        return float(animal.distress) if isinstance(animal, ForagerView) else 0.0

    def _get_breeding(self, animal: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability that a mature animal breeds.

        The animal needs the age `maturity` and an empty neighbouring cell, and happiness raises the probability
        `reproduction`.
        """
        if not isinstance(animal, ForagerView) or animal.age < system.get_parameter('maturity'):
            return 0.0
        if not self._get_empty_cells(animal):
            return 0.0
        mood = system.get_parameter('emotions') * (animal.happiness - animal.distress)
        return float(system.get_parameter('reproduction') * (1 + mood))

    @staticmethod
    def _grow_older(organism: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Raise the age of a living plant or animal by one step."""
        if organism.alive and isinstance(organism, PlantView | ForagerView):
            organism.age = float(organism.age) + StigmergicPredatorPreySystem._get_one(organism, system)

    @staticmethod
    def _grow_hungry(animal: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Raise the hunger of a living animal by one step."""
        if animal.alive and isinstance(animal, ForagerView):
            animal.hunger = float(animal.hunger) + StigmergicPredatorPreySystem._get_one(animal, system)

    def _eat(self, animal: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Let an animal eat the food in its cell, which clears its hunger and dies."""
        groups = set(system.get_groups('food'))
        for food in [other for other in animal.get_agents_here() if other.group in groups]:
            if animal.alive and food.alive and isinstance(animal, ForagerView):
                animal.hunger = animal.hunger + self._get_fed(food, animal, system)
                food.remove()

    def _mark(self, animal: AgentViewProtocol, system: SystemViewProtocol, *, marks: tuple[str, str]) -> None:
        """Mark the cell of an animal guided by emotions with its happiness and distress, in that order."""
        cell = animal.location_key
        if not animal.alive or not self._feels(animal, cell, system):
            return
        happiness = self._get_marked_happiness(animal, cell, system)
        distress = self._get_marked_distress(animal, cell, system)
        system.deposit(f'{MARKS}.{marks[0]}', cell, happiness)
        system.deposit(f'{MARKS}.{marks[1]}', cell, distress)

    def _feel_happiness(self, animal: AgentViewProtocol, system: SystemViewProtocol, *, mark: str) -> None:
        """Set the happiness of an animal from its meal and the happiness marked around it."""
        if isinstance(animal, ForagerView):
            animal.happiness = float(self._get_happiness(animal, system, mark))

    def _feel_distress(self, animal: AgentViewProtocol, system: SystemViewProtocol, *, mark: str) -> None:
        """Set the distress of an animal from its experience and the distress marked around it."""
        if isinstance(animal, ForagerView):
            animal.distress = float(self._get_distress(animal, system, mark))

    @staticmethod
    def _get_rule(
        label: str,
        group: str,
        rule: Callable[..., None],
        params: Mapping[str, object] | None = None,
        **roles: str,
    ) -> Interaction:
        """Return the interaction that runs a rule on every member of a group, in its activation."""
        return Interaction(
            label,
            roles={'target': group, **roles},
            laws=lambda s: [UpdateLaw(s.target, rule)],
            params=params,
        )

    def _get_plants(self, system: str, label: str) -> list[Interaction]:
        """Return the member interactions of a plant.

        A plant ages and spreads into an empty neighbouring cell at maturity.
        """
        return [
            self._get_rule(f'{label}_age', f'{system}/{label}', self._grow_older),
            BirthDeathInteraction(
                f'{label}_spreading',
                target=f'{system}/{label}',
                birth=self._spreads,
                placement=self._get_empty_cell,
                values=self._get_seedling,
                reset={'age': 0.0},
                schedule='member',
                params={'maturity': self.plant_maturity},
            ),
        ]

    @staticmethod
    def _get_seedling(plant: AgentViewProtocol | None, system: SystemViewProtocol) -> dict[str, object]:
        """Return the values of a new plant, which starts at the age 0."""
        del plant, system
        return {'age': 0.0}

    @staticmethod
    def _feel(
        animal: AgentViewProtocol,
        system: SystemViewProtocol,
        *,
        sense: Callable[[AgentViewProtocol, SystemViewProtocol], float],
    ) -> None:
        """Set the experience of an animal to what it senses in its cell."""
        if isinstance(animal, ForagerView):
            animal.experience = float(sense(animal, system))

    def _get_animals(
        self,
        system: str,
        label: str,
        element: type['ForagerElement'],
        sense: Callable[[AgentViewProtocol, SystemViewProtocol], float],
        traits: tuple[float, float, float],
    ) -> list[Interaction]:
        """Return the member interactions of an animal.

        An animal ages, starves, senses, moves and eats, feels, marks, and breeds. The traits are its `maturity`,
        `reproduction` and `starvation`, and the experience reads `starvation` for the anger of a predator.
        """
        group = f'{system}/{label}'
        marks = (element._food, element._happiness_mark, element._distress_mark)
        maturity, reproduction, starvation = traits
        emotions = float(self.emotions)
        feelings = {'emotions': emotions, 'memory': self.memory, 'communication': self.communication}
        return [
            self._get_rule(f'{label}_age', group, self._grow_older),
            self._get_rule(f'{label}_hunger', group, self._grow_hungry),
            BirthDeathInteraction(
                f'{label}_starvation',
                target=group,
                death=self._starves,
                schedule='member',
                params={'starvation': starvation},
            ),
            self._get_rule(f'{label}_experience', group, partial(self._feel, sense=sense), {'starvation': starvation}),
            MovementInteraction(
                f'{label}_foraging',
                target=group,
                step=partial(self._get_preferred, marks=marks),
                schedule='member',
                params={'emotions': emotions},
            ),
            self._get_rule(f'{label}_meal', group, self._eat, food=f'{system}/{element._food}'),
            self._get_rule(
                f'{label}_happiness',
                group,
                partial(self._feel_happiness, mark=element._happiness_mark),
                feelings,
            ),
            self._get_rule(
                f'{label}_distress',
                group,
                partial(self._feel_distress, mark=element._distress_mark),
                feelings,
            ),
            self._get_rule(
                f'{label}_marking',
                group,
                partial(self._mark, marks=(element._happiness_mark, element._distress_mark)),
                {'emotions': emotions},
            ),
            BirthDeathInteraction(
                f'{label}_breeding',
                target=group,
                birth=self._get_breeding,
                placement=self._get_empty_cell,
                inherit=('hunger',),
                reset={'age': 0.0},
                schedule='member',
                params={'emotions': emotions, 'maturity': maturity, 'reproduction': reproduction},
            ),
        ]

    @staticmethod
    def _get_random_cells(
        rng: np.random.Generator,
        width: int,
        height: int,
        counts: list[int],
    ) -> list[list[tuple[int, int]]]:
        """Return distinct random cells for several groups."""
        picks = rng.choice(width * height, size=sum(counts), replace=False)
        cells = [(int(pick % width), int(pick // width)) for pick in picks]
        bounds = np.cumsum([0, *counts])
        return [cells[start:end] for start, end in itertools.pairwise(bounds)]

    @staticmethod
    def _get_cells(cells: Sequence[tuple[int, int]]) -> dict[str, object]:
        """Return the cells of the members of a group as their values `x` and `y`."""
        return {'x': np.array([cell[0] for cell in cells]), 'y': np.array([cell[1] for cell in cells])}

    def _build_system(self) -> System:
        """Return the system of plants, prey, and predators on a grid."""
        rng = check_random_state(self.random_state)
        plant_cells, prey_cells, predator_cells = self._get_random_cells(
            rng,
            self.shape[0],
            self.shape[1],
            [self.plants, self.prey, self.predators],
        )
        grid = LatticeSpace(self.shape, boundary='periodic')
        groups = [
            PlantElement(
                PLANTS,
                age=rng.integers(0, 4, self.plants).astype(float),
                values=self._get_cells(plant_cells),
                n_members=self.plants,
                space=grid,
            ),
            StigmergicPreyElement(
                PREY,
                values=self._get_cells(prey_cells),
                n_members=self.prey,
                space=grid,
            ),
            StigmergicPredatorElement(
                PREDATORS,
                values=self._get_cells(predator_cells),
                n_members=self.predators,
                space=grid,
            ),
        ]
        marks = EmotionMarksElement('marks', space=LatticeSpace(self.shape))
        evaporations = [
            EvaporationInteraction(f'evaporation_{mark}', target='marks', state=mark, evaporation=self.decay)
            for mark in EMOTIONS
        ]
        return System(
            self.label,
            systems=[
                System('life', elements=groups, space=grid),
                System('ground', elements=[marks], interactions=evaporations),
            ],
            interactions=[
                *self._get_plants('life', PLANTS),
                *self._get_animals(
                    'life',
                    PREY,
                    StigmergicPreyElement,
                    self._get_fear,
                    (self.prey_maturity, self.prey_reproduction, self.prey_starvation),
                ),
                *self._get_animals(
                    'life',
                    PREDATORS,
                    StigmergicPredatorElement,
                    self._get_anger,
                    (self.predator_maturity, self.predator_reproduction, self.predator_starvation),
                ),
            ],
        )


SYSTEM = 'stigmergic_predator_prey'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    StigmergicPredatorPreySystem(random_state=0).prepare().simulate(horizon=np.arange(101), observers=[observer])
)

# %%
# Populations with and without shared emotions
# --------------------------------------------
# The three populations should peak in turn, plants, then prey, then predators. Turning the shared emotions off
# changes how the animals move, and with it the timing of the prey boom and crash.

without = StigmergicPredatorPreySystem(emotions=False, random_state=0).prepare().simulate(horizon=np.arange(101))
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, run, title in zip(axes, [trajectory, without], ['with emotions', 'without'], strict=True):
    for kind in ['plants', 'prey', 'predators']:
        ax.plot(run.times, run.get_values(f'life/{kind}.count'), label=kind)
    ax.set_xlabel('step')
    ax.set_title(title)
axes[0].set_ylabel('organisms')
axes[0].legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the marks follow the emotions, the prey do not outlive their
# food, and evaporation decays every cell at its rate.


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


check_system(StigmergicPredatorPreySystem(random_state=0))

# Check that only animals with emotions mark the ground.
marks = {}
for emotions in (True, False):
    system = (
        StigmergicPredatorPreySystem(
            shape=(20, 20),
            plants=100,
            prey=40,
            predators=10,
            emotions=emotions,
            random_state=0,
        )
        .prepare()
        .system_
    )
    trajectory = _run_until(system, 10, random_state=0)
    marks[emotions] = trajectory.get_values('ground/marks.prey_happiness')[-1].sum()
    assert trajectory.get_values('life/prey.count')[-1] > 0
assert marks[True] > 0
assert marks[False] == 0

# Check that prey starve within their starvation time once the plants are gone, offspring included.
trajectory = _run_until(StigmergicPredatorPreySystem(random_state=1), 60, random_state=1)
plants = [len(trajectory.get_agents('life/plants', frame).ids) for frame in range(len(trajectory.times))]
prey = [len(trajectory.get_agents('life/prey', frame).ids) for frame in range(len(trajectory.times))]
gone = plants.index(0)
assert prey[gone + 12] == 0

# Check that the mark of every cell of a field decays exponentially at the rate of the evaporation.
marks = Element('marks', values={'level': np.array([1.0, 2.0, 3.0, 4.0])}, space=LatticeSpace((4,)))
evaporation = EvaporationInteraction('evaporation', target='marks', state='level', evaporation=0.5)
system = System(elements=[marks], interactions=[evaporation])
trajectory = system.prepare().simulate(horizon=_horizon(1, 0.001))
expected = np.array([1.0, 2.0, 3.0, 4.0]) * np.exp(-0.5)
np.testing.assert_allclose(np.asarray(trajectory.get_values('marks.level'))[-1], expected, rtol=1e-3)

# Check that the rate of evaporation is a parameter of the system that `set_params` changes.
system = System(
    elements=[Element('marks', values={'level': 1.0})],
    interactions=[EvaporationInteraction('evaporation', target='marks', state='level')],
)
system.set_params(evaporation__evaporation=2.0)
trajectory = system.prepare().simulate(horizon=_horizon(1, 0.001))
np.testing.assert_allclose(float(trajectory.get_values('marks.level')[-1]), np.exp(-2.0), rtol=1e-3)

# Check that the rate of evaporation cannot be negative.
evaporation = EvaporationInteraction('evaporation', target='marks', evaporation=-1.0)
system = System(elements=[Element('marks', values={'level': 1.0})], interactions=[evaporation])
with expect_error(ValidationError, 'evaporation'):
    system.prepare()
assert '\nReferences:\n' in str(StigmergicPredatorPreySystem.__doc__)
