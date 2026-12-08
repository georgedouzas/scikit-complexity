"""Epidemiology systems: epidemics among people who share locations of a city.

The epidemics spread on the contacts of people who visit the same locations of a synthetic city.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Array, IntArray, Observable, PerMember, Role, check_random_state

SUSCEPTIBLE, INFECTED, RECOVERED = 0.0, 1.0, 2.0


class CommuterView(AgentViewProtocol, Protocol):
    """View of a commuter, with its states as attributes.

    The rules of `CommuterElement` read them with checked types.
    """

    health: float
    node: int


class CommuterElement(Element):
    """Person of a synthetic city with an SIR health state.

    The person sleeps at home and spends the day at a workplace.

    The home and the workplace, which the colocation holds, are the locations the person visits, the edges of the person
    in the bipartite graph of people and locations. Health is 0 susceptible, 1 infected, or 2 recovered.

    Args:
        label:
            The label of the person or of the group of people.

        health:
            The health state.

        node:
            The location the person is at, a node of the network of locations.

        n_members:
            The number of people, or `None` for one.

        space:
            The network of locations, or `None` for none.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import CommuterElement
        >>> CommuterElement('person', health=1.0).health
        1.0
    """

    _visual = ('agents', {'color_by': 'health', 'color_range': (0.0, 2.0)})

    def __init__(
        self,
        label: str,
        *,
        health: Annotated[float | Array, NN] = 0.0,
        node: int | IntArray = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.health = health
        self.node = node


class ColocationInteraction(Interaction):
    """Daily movement of people between home and work, and infection at locations.

    A step is half a day: in even steps every person is at home and in odd steps at the workplace, unless workplaces
    are closed, the time-labelled visits of the bipartite graph of people and locations of EpiSims. At every step a
    susceptible person is infected with the probability `1 - (1 - p)^k` by the `k` infected people at the same location,
    and an infected person recovers with the probability `gamma`.

    Args:
        label:
            The label of the interaction.

        people:
            The path of the agent group of people.

        p:
            The probability of transmission per infected contact and step.

        gamma:
            The probability of recovery per step.

        closed:
            Whether the workplaces are closed, so people stay at home.

        home:
            The location of the home of every person.

        work:
            The location of the workplace or school of every person.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ColocationInteraction
        >>> ColocationInteraction('contacts', people='people', p=0.02).p
        0.02
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        people: Role,
        p: float = 0.05,
        gamma: float = 0.1,
        closed: bool = False,
        home: Annotated[npt.ArrayLike, PerMember('people'), NN] = 0.0,
        work: Annotated[npt.ArrayLike, PerMember('people'), NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.people = people
        self.p = p
        self.gamma = gamma
        self.closed = closed
        self.home = home
        self.work = work

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of a half day.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._visit)]

    def _visit(self, system: SystemView) -> None:
        """Move every person to the location of the half day, then infect and recover.

        Args:
            system:
                The system.
        """
        people = cast(list[CommuterView], system.get_agents(self.people))
        at_work = round(system.time) % 2 == 1 and not self.closed
        place = 'work' if at_work else 'home'
        places = np.array([int(system.get_parameter(place, person)) for person in people])
        health = np.array([person.health for person in people])
        infected = np.bincount(places[health == INFECTED], minlength=places.max() + 1)[places]
        draws = system.random_state.random(len(people))
        infection = (health == SUSCEPTIBLE) & (draws < 1 - (1 - system.get_parameter('p')) ** infected)
        recovery = (health == INFECTED) & (draws < system.get_parameter('gamma'))
        health = np.where(infection, INFECTED, np.where(recovery, RECOVERED, health))
        for person, place, state in zip(people, places, health, strict=True):
            person.node = int(place)
            person.health = float(state)


class EpisimsCitySystem(BaseSystem):
    """A synthetic city in the spirit of EpiSims.

    People infect those they meet at home and at work.

    EpiSims models a city as a bipartite graph of people and locations whose edges are visits labelled with their times,
    and spreads disease between people at the same location. Here every person belongs to a household of mean size
    `household` and a workplace or school of mean size `workplace`, the people sleep at home and work by day, and the
    disease spreads by SIR contacts at every location. The locations form a network whose edges join a home to the
    workplaces of its members, the projection of the bipartite graph onto the locations. Households spread the disease
    within families and workplaces between them, so closing the workplaces, one of the interventions EpiSims was built
    to compare, confines outbreaks to households. The system has the health states of the agent group `people` on the
    locations, and the colocation `contacts` holds their homes and workplaces.

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

    Args:
        people:
            The number of people.

        household:
            The mean size of a household.

        workplace:
            The mean size of a workplace or school.

        p:
            The probability of transmission per infected contact and half day.

        gamma:
            The probability of recovery per half day.

        infected:
            The initial number of infected people.

        closed:
            Whether the workplaces are closed.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the households, the workplaces, and the initial infections.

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
        - Eubank et al. 2004
        - Raman 2021

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import EpisimsCitySystem
        >>> EpisimsCitySystem(people=100, random_state=0).prepare().system_.elements[0].n_members
        100
    """

    _horizon = 200

    _topics = ('agents', 'contact network', 'bipartite', 'commuting', 'episims')

    def __init__(
        self,
        *,
        people: int = 1000,
        household: float = 3.0,
        workplace: float = 20.0,
        p: float = 0.05,
        gamma: float = 0.1,
        infected: int = 5,
        closed: bool = False,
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
        self.people = people
        self.household = household
        self.workplace = workplace
        self.p = p
        self.gamma = gamma
        self.infected = infected
        self.closed = closed

    def _build_system(self) -> System:
        """Return the system of a synthetic city in the spirit of EpiSims."""
        rng = check_random_state(self.random_state)
        homes = rng.integers(0, max(1, round(self.people / self.household)), self.people)
        n_homes = int(homes.max()) + 1
        works = n_homes + rng.integers(0, max(1, round(self.people / self.workplace)), self.people)
        graph = nx.Graph()
        graph.add_nodes_from(range(int(works.max()) + 1))
        graph.add_edges_from(zip(homes.tolist(), works.tolist(), strict=True))
        health = np.zeros(self.people)
        health[rng.choice(self.people, size=self.infected, replace=False)] = 1.0
        space = NetworkSpace(graph)
        group = CommuterElement(
            'people',
            health=health,
            node=homes,
            n_members=self.people,
            space=space,
        )
        contacts = ColocationInteraction(
            'contacts',
            people='people',
            p=self.p,
            gamma=self.gamma,
            closed=self.closed,
            home=homes.astype(float),
            work=works.astype(float),
        )
        return System(self.label, elements=[group], interactions=[contacts], space=space)
