"""
# EpiSims city

People of a synthetic city sleep in households and spend the day at workplaces, and infect the people they meet at
either. Households carry the disease within families and workplaces between them, so closing the workplaces confines
an outbreak to a few households.
"""

# %%
# The example builds `EpisimsCitySystem` with a thousand people, and the observer saves every half day with the default
# blueprint, whose primary view is the network of locations with the people on it.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, IntArray, Observable, PerMember, Role, check_random_state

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
    """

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


SYSTEM = 'episims_city'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = EpisimsCitySystem(random_state=0).prepare().simulate(horizon=200, observers=[observer])

# %%
# Closing workplaces
# ------------------
# With the workplaces open the epidemic should reach most people, and with them closed it should stay in the households
# of the first cases.


def compartments(trajectory):
    health = np.array([trajectory.get_agents('people', frame).values['health'] for frame in range(201)])
    return [(health == state).mean(axis=1) for state in (0, 1, 2)]


closed = EpisimsCitySystem(closed=True, random_state=0).prepare().simulate(horizon=200)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, run, title in ((axes[0], trajectory, 'workplaces open'), (axes[1], closed, 'closed')):
    for share, name in zip(compartments(run), ('susceptible', 'infected', 'recovered'), strict=True):
        ax.plot(np.arange(201) / 2, share, label=name)
    ax.set_xlabel('day')
    ax.set_title(title)
axes[0].set_ylabel('share of people')
axes[0].legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the epidemic reaches most of the city through the workplaces
# and stays in the households when they close, and people alternate between home and work.


def _final_size(closed, seed):
    """Return the share of recovered people after 200 half days."""
    run = (
        EpisimsCitySystem(people=500, closed=closed, random_state=seed)
        .prepare()
        .system_.set_params(random_state=seed)
        .prepare()
        .simulate(horizon=200)
    )
    return float((run.get_agents('people', 200).values['health'] == 2).mean())


check_system(EpisimsCitySystem(random_state=0))
open_sizes = [_final_size(False, seed) for seed in range(2)]
closed_sizes = [_final_size(True, seed) for seed in range(2)]
assert min(open_sizes) > 0.8
assert max(closed_sizes) < 0.1

city = EpisimsCitySystem(people=50, random_state=0).prepare()
run = city.simulate(horizon=4)
params = city.system_.get_params()
agents = run.get_agents('people', 3)
np.testing.assert_array_equal(np.asarray(agents.locations).ravel(), params['contacts__work'][agents.members])
agents = run.get_agents('people', 4)
np.testing.assert_array_equal(np.asarray(agents.locations).ravel(), params['contacts__home'][agents.members])
