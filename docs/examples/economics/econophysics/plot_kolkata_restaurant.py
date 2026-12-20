"""
# Kolkata Paise Restaurant

Every evening as many diners as restaurants each pick a restaurant, and each restaurant serves one of the diners who
come. Choosing at random leaves about a third of the restaurants empty, while diners who stay where they were served
and leave crowded restaurants with the stochastic crowd avoiding strategy fill about four fifths of them.
"""

# %%
# Two hundred crowd avoiding diners return to last evening's restaurant with probability one over the crowd they
# found there, and otherwise move to another random restaurant. The blueprint shows the utilization, the fraction of
# restaurants that serve a meal.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system, expect_error
from shared.general.agents import ChoiceInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

STRATEGIES = ('random', 'crowd_avoiding')


@runtime_checkable
class DinerView(AgentViewProtocol, Protocol):
    """Diner as the rules see it.

    It reads its `restaurant`, the `crowd` there, and whether it was `served`.
    """

    restaurant: float
    crowd: float
    served: float


class DinerElement(Element):
    """Diner of the Kolkata Paise Restaurant problem.

    It goes to one restaurant every evening.

    Args:
        label:
            The label of the agent or group.

        restaurant:
            The restaurant chosen last, from 0 to the number of restaurants minus one.

        crowd:
            The number of diners at that restaurant, 0 before the first evening.

        served:
            Whether the diner got a meal, 1 or 0.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        restaurant: Annotated[object, NN] = 0.0,
        crowd: Annotated[object, NN] = 0.0,
        served: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.restaurant = restaurant
        self.crowd = crowd
        self.served = served


class CrowdAvoidanceInteraction(ChoiceInteraction):
    """Stochastic crowd avoidance of diners, who leave crowded restaurants.

    A diner returns to last evening's restaurant with probability `1 / n`, with `n` the crowd it found there, and
    otherwise moves to one of the other restaurants at random, which raises the utilization to about 0.8. It is a
    Metropolis choice of intensity 1 where every other restaurant has utility 0 and staying has the utility
    `-log(1 - 1 / n)`, so a proposed move is accepted with probability `1 - 1 / n`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of diners.

        options:
            The restaurants, from 0 to their number minus one.

        state:
            The state of the diners that holds their restaurant.

        intensity:
            The intensity of choice, 1 for the stay probability `1 / n`.

        activity:
            The probability that a diner revises its choice in an evening.

        phase:
            The phase the choice runs in, or `None` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        options: Sequence[float],
        state: str = 'restaurant',
        intensity: float = 1.0,
        activity: float = 1.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(
            label,
            target=target,
            state=state,
            options=options,
            utility=self._get_utility,
            rule='metropolis',
            intensity=intensity,
            activity=activity,
            schedule='synchronous',
            phase=phase,
        )

    def _get_utility(self, agent: DinerView, system: SystemViewProtocol, option: float) -> float:
        """Return the utility of a restaurant.

        It is 0 for another restaurant and `-log(1 - 1 / n)` for staying at a crowd of `n`.
        """
        if option != getattr(agent, self.state) or agent.crowd < 1:
            return 0.0
        if agent.crowd == 1:
            return math.inf
        return -math.log1p(-1 / agent.crowd)


class RestaurantsInteraction(Interaction):
    """Restaurants that each serve one meal every evening.

    The meal goes to one of the diners who come, chosen at random. The diners are grouped by their restaurant. Every
    diner learns the crowd at its restaurant, and the first of the group in a random order is served. The interaction
    reports the fraction of restaurants that serve a meal.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of diners.

        n_restaurants:
            The number of restaurants.

        by:
            The state of the diners that holds their restaurant.

        phase:
            The phase the restaurants serve in, or `None` for the default phase.
    """

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('utilization',)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        n_restaurants: int = 100,
        by: str = 'restaurant',
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.n_restaurants = n_restaurants
        self.by = by
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the serving and then the reporting of every evening as rules of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context, self._serve, phase=self.phase),
            UpdateLaw(context, self._report, phase=self.phase),
        ]

    def _serve(self, system: SystemViewProtocol) -> None:
        """Group the diners by their restaurant and serve every restaurant, in random order.

        The diners of a restaurant come in a random order, and the restaurants are visited in a random order.

        Args:
            system:
                The system view of the restaurants.
        """
        shared: dict[float, list[AgentViewProtocol]] = {}
        for agent in system.get_agents('target'):
            if agent.alive:
                shared.setdefault(float(getattr(agent, self.by)), []).append(agent)
        groups = []
        for value in sorted(shared):
            members = shared[value]
            groups.append([members[int(index)] for index in system.random_state.permutation(len(members))])
        for index in system.random_state.permutation(len(groups)):
            self._act_on(groups[int(index)], system)

    def _act_on(self, members: list[AgentViewProtocol], system: SystemViewProtocol) -> None:
        """Tell every diner of a restaurant its crowd and serve the first diner.

        Args:
            members:
                The diners at one restaurant, in random order.

            system:
                The system view of the restaurants.
        """
        diners = [member for member in members if isinstance(member, DinerView)]
        for position, member in enumerate(diners):
            member.crowd = float(len(diners))
            member.served = float(position == 0)

    def _report(self, system: SystemViewProtocol) -> None:
        """Report the fraction of restaurants with at least one diner.

        Args:
            system:
                The system view of the restaurants.
        """
        visited = {float(getattr(agent, self.by)) for agent in system.get_agents('target')}
        system.report('utilization', len(visited) / self.n_restaurants)


class KolkataRestaurantSystem(BaseSystem):
    """The Kolkata Paise Restaurant problem.

    Diners spread over restaurants that serve one meal each. With random choice the expected utilization of `N`
    restaurants by `N` diners is `1 - 1/e`, about 0.632, and with the stochastic crowd avoiding strategy it settles near
    0.8. The system has the group `diners`, the choice `choice` of a restaurant every evening, uniform or by crowd
    avoidance, and the interaction `restaurants`, which reports the fraction of restaurants that serve a meal
    `restaurants.utilization`.

    Args:
        n_agents:
            The number of diners.

        n_restaurants:
            The number of restaurants, or `None` for as many as diners.

        strategy:
            `'random'` or `'crowd_avoiding'`.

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

    Raises:
        ValueError:
            The strategy is unknown.

    References:
        - Chakrabarti et al. 2009
        - Ghosh et al. 2010
        - Carmichael and Hadzikadic 2019 ch. 9
    """

    _topics = ('kolkata paise restaurant', 'agents', 'resource allocation', 'minority game')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        n_restaurants: int | None = None,
        strategy: str = 'random',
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
        self.n_restaurants = n_restaurants
        self.strategy = strategy

    def _check(self) -> None:
        """Raise an error for a strategy the system cannot take.

        Raises:
            ValidationError:
                The strategy is unknown, named in the message.
        """
        super()._check()
        if self.strategy not in STRATEGIES:
            error_msg = f'The strategy of the system {self.label!r} must be one of {STRATEGIES}, not {self.strategy!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        n_restaurants = self.n_restaurants
        n_restaurants = self.n_agents if n_restaurants is None else n_restaurants
        options = [float(restaurant) for restaurant in range(n_restaurants)]
        choices = check_random_state(self.random_state).integers(n_restaurants, size=self.n_agents).astype(float)
        diners = DinerElement('diners', restaurant=choices, n_members=self.n_agents)
        choice = (
            CrowdAvoidanceInteraction('choice', target='diners', options=options)
            if self.strategy == 'crowd_avoiding'
            else ChoiceInteraction(
                'choice',
                target='diners',
                state='restaurant',
                options=options,
                utility=lambda agent, system, option: 0.0,
                intensity=0.0,
                schedule='synchronous',
            )
        )
        restaurants = RestaurantsInteraction('restaurants', target='diners', n_restaurants=n_restaurants)
        return System(self.label, elements=[diners], interactions=[choice, restaurants])


SYSTEM = 'kolkata_restaurant'
EVENINGS = 100

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/reporters/restaurants.utilization',
        name='utilization',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = KolkataRestaurantSystem(n_agents=200, strategy='crowd_avoiding', random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=EVENINGS)

# %%
# Utilization of the two strategies
# ---------------------------------
# A restaurant chosen by none of `N` random diners has probability `(1 - 1/N)^N ~ 1/e`, so random choice uses
# `1 - 1/e ~ 0.632` of the restaurants. Ghosh, Chatterjee, Mitra, and Chakrabarti found about 0.8 for the stochastic
# crowd avoiding strategy, reached within a few evenings.

random = KolkataRestaurantSystem(n_agents=200, strategy='random', random_state=0).prepare().simulate(horizon=EVENINGS)
fig, ax = plt.subplots(figsize=(7, 4))
times = trajectory.times
for label, run in [('random', random), ('crowd avoiding', trajectory)]:
    values = run.get_values('restaurants.utilization')
    ax.plot(times, values, lw=0.8, label=f'{label}, mean {np.nanmean(values[20:]):.3f}')
ax.axhline(1 - 1 / np.e, color='C0', linestyle='--', label='1 - 1/e')
ax.axhline(0.8, color='C1', linestyle='--', label='0.8')
ax.set_ylim(0.5, 1)
ax.set_xlabel('evening')
ax.set_ylabel('utilization')
ax.set_title('Fraction of restaurants that serve a meal')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must; random choice uses `1 - 1/e` of the restaurants and stochastic crowd avoidance
# about 0.8, and an unknown strategy is rejected.


check_system(KolkataRestaurantSystem(n_agents=200, strategy='crowd_avoiding', random_state=0))

utilization = {}
for strategy in ('random', 'crowd_avoiding'):
    built = KolkataRestaurantSystem(n_agents=200, strategy=strategy, random_state=0).prepare().system_
    values = built.set_params(random_state=0).prepare().simulate(horizon=60).get_values('restaurants.utilization')
    utilization[strategy] = np.mean(values[20:])
assert math.isclose(utilization['random'], 1 - 1 / np.e, abs_tol=0.02)
assert math.isclose(utilization['crowd_avoiding'], 0.8, abs_tol=0.04)

with expect_error(ValidationError, "strategy of the system 'model'"):
    KolkataRestaurantSystem(strategy='greedy', label='model', random_state=0).prepare()
