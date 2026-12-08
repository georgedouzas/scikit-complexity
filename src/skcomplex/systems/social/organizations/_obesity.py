"""Obesity systems: people whose weight follows the meals they buy.

They buy the meals near home and work.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import pairs
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from ...general.agents import MovementInteraction

MEAL_RANGES = ((400.0, 900.0), (600.0, 1100.0), (800.0, 1500.0))
HABIT_RANGES = ((0.0, 0.5), (0.25, 0.75), (0.5, 1.0))
DAYS_PER_WEEK = 7
KCAL_PER_KG = 7700.0
MALE_SHARE = 0.5
MEALS = ('home', 'work', 'evening')


class EaterView(AgentViewProtocol, Protocol):
    """View of a person of the obesity system.

    Its states and parameters are attributes.
    """

    weight: float
    calories: float
    bmi: float
    day: float


class RestaurantView(AgentViewProtocol, Protocol):
    """View of a restaurant of the obesity system.

    Its states and parameters are attributes.
    """

    sold: float
    sold_high: float


def basal_metabolic_rate(weight: float, height: float, age: float, male: float) -> float:
    """Return the daily basal metabolic rate of the revised Harris-Benedict equation.

    It is in kilocalories.

    Args:
        weight:
            The weight in kilograms.

        height:
            The height in centimetres.

        age:
            The age in years.

        male:
            1 for a man and 0 for a woman.

    Returns:
        rate:
            The basal metabolic rate per day.

    Examples:
        >>> from skcomplex.systems.social.organizations import basal_metabolic_rate
        >>> round(basal_metabolic_rate(70.0, 175.0, 30.0, 1.0))
        1696
    """
    if male:
        return 88.362 + 13.397 * weight + 4.799 * height - 5.677 * age
    return 447.593 + 9.247 * weight + 3.098 * height - 4.330 * age


type Meals = list[tuple[EaterView, RestaurantView]]


class EaterElement(Element):
    """Person of the obesity system.

    The person goes from home to work and back every day and eats near each place. The moves and the meals of the day
    are movements and a `MealInteraction` of the system, in the phases `home`, `work`, and `evening`, and the moves
    `go_home` and `go_work` hold the positions `home` and `work` of every person. The calories of a
    meal are drawn from the bottom, middle, or top half of the restaurant's range by the eating habit, which the meals
    hold. In the phase `week`, every seventh step, the weight changes by the calories eaten beyond seven days of the
    expenditure, the basal metabolic rate times the `activity` factor of `DietInteraction`, which holds the height, the
    age, and the sex of every person, at 7700 kilocalories per kilogram.

    Args:
        label:
            The label of the agent or group.

        weight:
            The weight in kilograms.

        calories:
            The calories eaten so far this week.

        bmi:
            The body mass index.

        day:
            The number of days lived in the system.

        values:
            Further values by name, such as the position `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The plane whose axes `x` and `y` place the members, or `None` for none.

    Examples:
        >>> from skcomplex.systems.social.organizations import EaterElement
        >>> group = EaterElement('people', weight=80.0, n_members=5)
        >>> group.label, group.n_members
        ('people', 5)
    """

    _visual = ('agents', {'color_by': 'bmi', 'color_range': (18.5, 35.0)})

    def __init__(
        self,
        label: str,
        *,
        weight: Annotated[object, RealSet.open(0, oo)] = 70.0,
        calories: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        bmi: Annotated[object, RealSet.open(0, oo)] = 24.0,
        day: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.weight = weight
        self.calories = calories
        self.bmi = bmi
        self.day = day

    @staticmethod
    def _go_home(agent: EaterView, system: SystemView) -> npt.NDArray[np.float64]:
        """Return the position of the home of a person, which `go_home` holds.

        Args:
            agent:
                The person.

            system:
                The system.

        Returns:
            position:
                The position of the home.
        """
        return np.array([system.get_parameter(f'go_home.home[{axis}]', agent) for axis in range(2)])

    @staticmethod
    def _go_to_work(agent: EaterView, system: SystemView) -> npt.NDArray[np.float64]:
        """Return the position of the workplace of a person, which `go_work` holds.

        Args:
            agent:
                The person.

            system:
                The system.

        Returns:
            position:
                The position of the workplace.
        """
        return np.array([system.get_parameter(f'go_work.work[{axis}]', agent) for axis in range(2)])


class DietInteraction(Interaction):
    """Days and weekly weight change of the people of the obesity system.

    Every evening a person counts one more day lived in the system, and once a week its weight changes by the calories
    of the week beyond its basal needs, and a new week starts.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of people.

        day_phase:
            The phase the days are counted in.

        week_phase:
            The phase the weight changes in.

        activity:
            The factor of the basal metabolic rate a person spends a day, 1.2 when sedentary and 1.9 when very active.

        height:
            The height of every person in centimetres.

        age:
            The age of every person in years.

        male:
            1 for every man and 0 for every woman.

    Examples:
        >>> from skcomplex.systems.social.organizations import DietInteraction
        >>> DietInteraction('diet', target='people').week_phase
        'week'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        day_phase: str | None = 'evening',
        week_phase: str | None = 'week',
        activity: float = 1.55,
        height: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 170.0,
        age: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 40.0,
        male: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.day_phase = day_phase
        self.week_phase = week_phase
        self.activity = activity
        self.height = height
        self.age = age
        self.male = male

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the counting of the days and the change of the weight as the rules of every person.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context.target, self._count_day, phase=self.day_phase),
            UpdateLaw(context.target, self._gain_weight, phase=self.week_phase),
        ]

    def _count_day(self, agent: EaterView, system: SystemView) -> None:
        """Count one more day lived in the system.

        Args:
            agent:
                The person.

            system:
                The system.
        """
        agent.day += 1

    def _gain_weight(self, agent: EaterView, system: SystemView) -> None:
        """Change the weight by the calories of the week, and start a new week.

        Only the calories beyond the basal needs count.

        Args:
            agent:
                The person.

            system:
                The system.
        """
        height, age, male = (system.get_parameter(name, agent) for name in ('height', 'age', 'male'))
        rate = basal_metabolic_rate(agent.weight, height, age, male)
        needs = DAYS_PER_WEEK * system.get_parameter('activity') * rate
        agent.weight += (agent.calories - needs) / KCAL_PER_KG
        agent.calories = 0.0
        agent.bmi = agent.weight / (height / 100) ** 2


class MealInteraction(Interaction):
    """Meals of the people of the obesity system at the restaurants around them.

    In the phases `home`, `work`, and `evening` every person, in a random order, eats one meal at a random restaurant
    within `reach`, or at the nearest restaurant when none is within reach. The calories of a meal are drawn from the
    bottom, middle, or top half of the calorie range of the kind of the restaurant by the eating habit of the person,
    and the sale is counted on the restaurant. The meals hold the habit of every person and the kind of every
    restaurant.

    Args:
        label:
            The label of the interaction.

        people:
            The path of the group of people.

        restaurants:
            The path of the group of restaurants.

        reach:
            The distance within which a person looks for a restaurant.

        habit:
            The eating habit of every person: low at 0, medium at 1, or high at 2.

        kind:
            The kind of every restaurant: a market at 0, a restaurant at 1, or a fast food outlet at 2.

    Examples:
        >>> from skcomplex.systems.social.organizations import MealInteraction
        >>> MealInteraction('meals', people='people', restaurants='restaurants', reach=20.0).reach
        20.0
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        people: Role,
        restaurants: Role,
        reach: Annotated[float, RealSet.open(0, oo)] = 30.0,
        habit: Annotated[npt.ArrayLike, PerMember('people'), NN] = 1.0,
        kind: Annotated[npt.ArrayLike, PerMember('restaurants'), NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.people = people
        self.restaurants = restaurants
        self.reach = reach
        self.habit = habit
        self.kind = kind

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the meals of every phase as the rules of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._eat, phase=phase) for phase in MEALS]

    def _eat(self, system: SystemView) -> None:
        """Let every person eat a meal at a restaurant within reach, or the nearest one, in random order."""
        people = cast(list[EaterView], system.get_agents('people'))
        restaurants = cast(list[RestaurantView], system.get_agents('restaurants'))
        found = cast(
            Meals,
            list(
                pairs(
                    people,
                    restaurants,
                    system.random_state,
                    'partners',
                    candidates=system.get_parameter('reach'),
                    fallback='nearest',
                ),
            ),
        )
        for index in system.random_state.permutation(len(found)):
            eater, restaurant = found[int(index)]
            if eater.alive and restaurant.alive:
                self._serve(eater, restaurant, system)

    @staticmethod
    def _serve(eater: EaterView, restaurant: RestaurantView, system: SystemView) -> None:
        """Credit a person with the calories of a meal drawn by its habit, and count the sale on the restaurant."""
        low, high = MEAL_RANGES[int(system.get_parameter('kind', restaurant))]
        start, stop = HABIT_RANGES[int(system.get_parameter('habit', eater))]
        calories = float(system.random_state.uniform(low + start * (high - low), low + stop * (high - low)))
        eater.calories += calories
        restaurant.sold += 1
        restaurant.sold_high += float(calories > (low + high) / 2)


class RestaurantElement(Element):
    """Restaurant of the obesity system.

    It is a market, a restaurant, or a fast food outlet, the kind that the meals hold.

    Args:
        label:
            The label of the agent or group.

        sold:
            The number of meals sold.

        sold_high:
            The number of meals sold from the top half of the restaurant's calorie range.

        values:
            Further values by name, such as the position `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The plane whose axes `x` and `y` place the members, or `None` for none.

    Examples:
        >>> from skcomplex.systems.social.organizations import RestaurantElement
        >>> group = RestaurantElement('restaurants', sold=2.0, n_members=3)
        >>> group.label, group.n_members
        ('restaurants', 3)
    """

    def __init__(
        self,
        label: str,
        *,
        sold: Annotated[object, NN] = 0.0,
        sold_high: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.sold = sold
        self.sold_high = sold_high


class ObesitySystem(BaseSystem):
    """The obesity system of adults who eat near home and work, one step per day.

    Homes, workplaces, and restaurants of three kinds lie at random, and the eating habits are split equally. At home,
    at work, and at home again a person eats one meal at a random restaurant within `reach`, or at the nearest
    restaurant when none is within reach, so that access changes what is eaten but never skips a meal. The system has
    the groups `people` and `restaurants`, and the moves `go_home` and `go_work` hold the homes and the workplaces.

    `simulate()` runs to time 70 by default, in frames at the default spacing of its form.

    Args:
        n_people:
            The number of people.

        n_places:
            The number of homes, of workplaces, and of restaurants.

        size:
            The side of the square the places lie in.

        reach:
            The distance within which a person looks for a restaurant.

        activity:
            The factor of the basal metabolic rate a person spends a day, 1.55 for moderate activity.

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
        - Lynch et al. 2019
        - Carmichael et al. 2019

    Examples:
        >>> from skcomplex.systems.social.organizations import ObesitySystem
        >>> [group.n_members for group in ObesitySystem(
        ...     n_people=10, n_places=4, random_state=0
        ... ).prepare().system_.elements]
        [10, 4]
    """

    _horizon = 70

    _topics = ('health', 'agents', 'continuous space', 'obesity')

    def __init__(
        self,
        *,
        n_people: int = 100,
        n_places: int = 20,
        size: float = 280.0,
        reach: float = 30.0,
        activity: float = 1.55,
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
        self.n_people = n_people
        self.n_places = n_places
        self.size = size
        self.reach = reach
        self.activity = activity

    def _check(self) -> None:
        """Raise an error for a reach that is not positive.

        Raises:
            ValidationError:
                The reach is not positive, named in the message.
        """
        super()._check()
        if self.reach <= 0:
            error_msg = f'The reach of the system {self.label!r} must be positive, not {self.reach!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        homes, works = rng.uniform(0, self.size, (2, self.n_places, 2))
        home, work = (
            homes[rng.integers(self.n_places, size=self.n_people)],
            works[rng.integers(self.n_places, size=self.n_people)],
        )
        male = (rng.random(self.n_people) < MALE_SHARE).astype(float)
        height = np.where(male > 0, rng.normal(176, 7, self.n_people), rng.normal(163, 7, self.n_people))
        weight = rng.normal(24, 3, self.n_people) * (height / 100) ** 2
        age = rng.uniform(18, 65, self.n_people)
        space = ContinuousSpace(extent=(self.size, self.size))
        people = EaterElement(
            'people',
            weight=weight,
            bmi=weight / (height / 100) ** 2,
            values={'x': home[:, 0], 'y': home[:, 1]},
            n_members=self.n_people,
            space=space,
        )
        kinds = rng.integers(0, 3, self.n_places).astype(float)
        x, y = rng.uniform(0, self.size, (self.n_places, 2)).T
        restaurants = RestaurantElement(
            'restaurants',
            values={'x': x, 'y': y},
            n_members=self.n_places,
            space=space,
        )
        diet = DietInteraction('diet', target='people', activity=self.activity, height=height, age=age, male=male)
        interactions: list[BaseInteraction] = [diet]
        held = {'home': {'home': home}, 'work': {'work': work}, 'evening': {}}
        for phase, step in (
            ('home', EaterElement._go_home),
            ('work', EaterElement._go_to_work),
            ('evening', EaterElement._go_home),
        ):
            params = held[phase] or None
            per_member = dict.fromkeys(held[phase], 'target') or None
            interactions.append(
                MovementInteraction(
                    f'go_{phase}',
                    target='people',
                    step=step,
                    phase=phase,
                    params=params,
                    per_member=per_member,
                ),
            )
        meals = MealInteraction(
            'meals',
            people='people',
            restaurants='restaurants',
            reach=self.reach,
            habit=np.arange(self.n_people) % 3,
            kind=kinds,
        )
        phases = {'home': {}, 'work': {}, 'evening': {}, 'week': {'period': DAYS_PER_WEEK}}
        return System(
            self.label,
            elements=[people, restaurants],
            interactions=[*interactions, meals],
            space=space,
            solver=MesaSolver(phases=phases),
        )
