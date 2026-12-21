"""
# Kauai population

One agent stands for each resident of the census regions of a map, here a small synthetic island. Residents commute
between their home, a facility of work, and a favourite place. Their sentiment follows the rules of Zanbaka et al. in
Carmichael et al. (2019 ch. 3 §4.3): it responds to events on the topics a resident weighs, and each resident chooses a
partner from its grid cell of 1 km, whose sentiment and its own converge at rates set by how strong each opinion is. The
census, the topics, and the demographics here are synthetic, and the security interactions and the adverse agents of
the chapter are left out.
"""

# %%
# The default island runs for thirty steps. The default blueprint shows the residents over the outlines of the regions.

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import shapely
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet
from shapely import Point, Polygon
from shapely.geometry import shape

import shared
from shared.checks import check_system, expect_error
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

AT_WORK = 1


AT_PLACE = 2


STOPS = 3


AGE_RANGE = 100.0


SENTIMENT_RANGE = 2.0


DEMOGRAPHIC_TERMS = 5


ISLAND_FOLDER = Path(shared.__file__).parents[1] / 'social' / 'organizations'


ISLAND_LAYERS = ('boundary', 'census', 'places', 'facilities')


MIN_WEIGHT = 0.5


OCCUPATION_SHARES = (
    0.48,
    2.80,
    0.54,
    2.65,
    1.22,
    14.97,
    4.97,
    24.25,
    3.63,
    1.66,
    1.41,
    14.26,
    7.69,
    3.31,
    2.85,
    8.09,
    5.20,
)


RACES = 6


GENDERS = 2


OLDEST_AGE = 90.0


class ResidentView(AgentViewProtocol, Protocol):
    """View of a resident of the Kauai population system.

    Its values are attributes.
    """

    sentiment: float
    home: Array
    visits: float


class ResidentElement(Element):
    """Resident of the Kauai population system.

    The resident lives, works, and spends time at points of a map. A resident starts at its home, a point of its census
    region, which the value `region` names, such as `values={'region': 'census_0'}`. It holds a sentiment between -1 and
    1. The commute holds the work and the favourite place of every resident, and the sentiment its topic weights and its
    demographic scalars of Carmichael et al. (2019 ch. 3 §4.2).

    Args:
        label:
            The label of the agent or group.

        sentiment:
            The initial sentiment.

        home:
            The point of the home, which the first commute sets to the initial location.

        visits:
            The number of steps the resident stood in its favourite place.

        values:
            Further values by name, such as the region `region` a resident starts in or its position `x` and `y`, or
            `None`.

        n_members:
            The number of residents, or `None` for one.

        space:
            The continuous space the residents live in, or `None`.
    """

    _visual = ('agents', {'color_by': 'sentiment', 'color_range': (-1.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        sentiment: Annotated[object, RealSet.closed(-1, 1)] = 0.0,
        home: npt.ArrayLike = (math.nan, math.nan),
        visits: object = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.sentiment = sentiment
        self.home = home
        self.visits = visits


class CommuteInteraction(MovementInteraction):
    """Commute of every resident in a cycle of three steps.

    The steps go to work, to its favourite place, and back home. The work and the favourite place are regions of the
    layers `facilities` and `places`, so a resident stands at a new uniform point of the region at every visit, and at
    the same point of its home. The commute holds the work and the favourite place of every resident.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of residents.

        work:
            The index of the facility of the work of every resident.

        favourite:
            The index of the favourite place of every resident.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        work: Annotated[npt.ArrayLike, PerMember('target'), NN] = 0.0,
        favourite: Annotated[npt.ArrayLike, PerMember('target'), NN] = 0.0,
    ) -> None:
        super().__init__(label, target=target, step=self._commute, schedule='member')
        self.work = work
        self.favourite = favourite

    @staticmethod
    def _commute(agent: AgentViewProtocol, system: SystemViewProtocol) -> object:
        """Return the destination of a resident at the current step.

        It is its work, its favourite place, or its home.
        """
        resident = cast(ResidentView, agent)
        if np.isnan(resident.home).any():
            resident.home = np.asarray(resident.location, dtype=float)
        stop = int(system.time) % STOPS
        if stop == AT_WORK:
            return system.get_region('facilities', int(system.get_parameter('work', resident)))
        if stop == AT_PLACE:
            return system.get_region('places', int(system.get_parameter('favourite', resident)))
        return resident.home


class PlaceVisitsInteraction(Interaction):
    """Count of the steps every resident stands in its favourite place.

    The place is read from the regions of the layer `places`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of residents.

        favourite:
            The parameter of another interaction that holds the favourite place of every resident, as
            `'<interaction>.<name>'`, such as `'commute.favourite'`.
    """

    def __init__(self, label: str, *, target: Role, favourite: str = 'commute.favourite') -> None:
        super().__init__(label)
        self.target = target
        self.favourite = favourite

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule that counts the visits of every resident.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self._count)]

    def _count(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Add 1 to the visits of a resident that stands in its favourite place."""
        resident = cast(ResidentView, agent)
        favourite = int(system.get_parameter(self.favourite, resident))
        resident.visits = float(resident.visits) + float(favourite in resident.get_regions_here('places'))


class SentimentInteraction(Interaction):
    """Sentiment of every resident.

    It responds to events and to the partner the resident chooses at each step. The rules are those of Zanbaka et al. in
    Carmichael et al. (2019 ch. 3 §4.3). An event is one or more entries `(time, topic, weight)`, and it changes the
    sentiment `S` to `S + sum(mu A_T (E_T - S))` over its topics, with `mu` the parameter `event_rate`, `A_T` the
    weight of the topic of the resident, and `E_T` the weight of the event (Eq. 5). The partner is the most likely of at
    most `partners` residents drawn from the grid cell of side `cell_size` of the resident, by `P = DSS / 2 + STI / 2`,
    with `DSS` the mean of five similarities and `STI` the share of topics both weigh (Eqs. 1 and 2). The two sentiments
    then change at once to `a1 + mu1 (a2 - a1)` and `a2 + mu2 (a1 - a2)`, with `mu = 1 - |a| CR` of each and `CR` the
    parameter `convergence` (Eq. 4). The chapter prints no definition of the terms of `DSS`, so here race, gender, and
    occupation count 1 when equal and 0 otherwise, and age and sentiment count one minus their distance over their
    range. A sentiment stays between -1 and 1.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of residents.

        events:
            The entries of the events as `(time, topic, weight)`.

        convergence:
            The convergence parameter `CR` of the interactions between residents.

        event_rate:
            The convergence rate `mu` of the response to an event.

        cell_size:
            The side of the grid cells of the space within which residents meet.

        partners:
            The largest number of residents drawn from the grid cell as possible partners.

        race:
            The index of the race of every resident.

        gender:
            The index of the gender of every resident.

        occupation:
            The index of the occupation of every resident.

        age:
            The age of every resident in years.

        weights:
            The weight of every topic for every resident, an array of one row per resident and one column per topic.
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        events: Sequence[tuple[int, int, float]] = (),
        convergence: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        event_rate: Annotated[float, RealSet.closed(0, 1)] = 0.05,
        cell_size: Annotated[float, RealSet.open(0, oo)] = 1000.0,
        partners: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
        race: Annotated[npt.ArrayLike, PerMember('target'), NN] = 0.0,
        gender: Annotated[npt.ArrayLike, PerMember('target'), NN] = 0.0,
        occupation: Annotated[npt.ArrayLike, PerMember('target'), NN] = 0.0,
        age: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.0,
        weights: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.events = events
        self.convergence = convergence
        self.event_rate = event_rate
        self.cell_size = cell_size
        self.partners = partners
        self.race = race
        self.gender = gender
        self.occupation = occupation
        self.age = age
        self.weights = weights

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule that moves the sentiment of every resident.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self._set_sentiment)]

    def _respond_to_events(self, resident: ResidentView, system: SystemViewProtocol) -> float:
        """Return the sentiment of a resident after the events of a step, by Eq.

        5.
        """
        sentiment, time, rate = resident.sentiment, int(system.time), system.get_parameter('event_rate')
        changes = [
            rate * system.get_parameter(f'weights[{topic}]', resident) * (weight - sentiment)
            for when, topic, weight in self.events
            if when == time
        ]
        return float(np.clip(sentiment + sum(changes), -1.0, 1.0))

    def _read_probability(self, first: ResidentView, second: ResidentView, system: SystemViewProtocol) -> float:
        """Return the probability of interaction of two residents, by Eqs.

        1 and 2.
        """
        ones, others = (
            [system.get_parameter(name, resident) for name in ('race', 'gender', 'occupation', 'age')]
            for resident in (first, second)
        )
        similarities = (
            *(float(one == other) for one, other in zip(ones[:3], others[:3], strict=True)),
            1 - abs(ones[3] - others[3]) / AGE_RANGE,
            1 - abs(first.sentiment - second.sentiment) / SENTIMENT_RANGE,
        )
        topics = range(np.shape(np.atleast_2d(self.weights))[-1])
        shared = np.mean(
            [
                system.get_parameter(f'weights[{topic}]', first) > 0
                and system.get_parameter(f'weights[{topic}]', second) > 0
                for topic in topics
            ],
        )
        return float(sum(similarities) / DEMOGRAPHIC_TERMS / 2 + shared / 2)

    @staticmethod
    def _read_grid_cell(resident: ResidentView, cell_size: float) -> tuple[int, ...]:
        """Return the grid cell of side `cell_size` of the location of a resident."""
        return tuple(np.floor(np.asarray(resident.location, dtype=float) / cell_size).astype(int).tolist())

    def _choose_partner(self, resident: ResidentView, system: SystemViewProtocol) -> ResidentView | None:
        """Return the most likely of the residents drawn from the grid cell of a resident.

        It is `None` without any.
        """
        cell_size = system.get_parameter('cell_size')
        cell = self._read_grid_cell(resident, cell_size)
        around = [cast(ResidentView, other) for other in resident.get_neighbors(cell_size * np.sqrt(2.0))]
        here = [other for other in around if self._read_grid_cell(other, cell_size) == cell]
        count = min(int(system.get_parameter('partners')), len(here))
        if count == 0:
            return None
        drawn = [here[int(index)] for index in system.random_state.choice(len(here), size=count, replace=False)]
        return max(drawn, key=lambda other: self._read_probability(resident, other, system))

    def _set_sentiment(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Set the sentiment of a resident after the step, and of its partner."""
        resident = cast(ResidentView, agent)
        own = self._respond_to_events(resident, system)
        partner = self._choose_partner(resident, system)
        if partner is None:
            resident.sentiment = own
            return
        other, convergence = partner.sentiment, system.get_parameter('convergence')
        partner.sentiment = other + (1 - abs(other) * convergence) * (own - other)
        resident.sentiment = float(own + (1 - abs(own) * convergence) * (other - own))


def _read_layer(layer: str) -> str:
    """Return the GeoJSON text of a layer of the synthetic island.

    mkdocs-gallery runs a script without `__file__`, so the layers are found from the gallery package.
    """
    return (ISLAND_FOLDER / f'island_{layer}.geojson').read_text()


def load_island_layers() -> dict[str, list[Polygon]]:
    """Return the polygons of every layer of the synthetic island.

    They are in a metric coordinate system.

    Returns:
        layers:
            The polygons of the layers `boundary`, `census`, `places`, and `facilities`, by the name of the layer.
    """
    return {
        layer: [shape(item['geometry']) for item in json.loads(_read_layer(layer))['features']]
        for layer in ISLAND_LAYERS
    }


def load_island_populations() -> list[int]:
    """Return the number of residents of every census region of the synthetic island.

    The regions are those of the census layer.

    Returns:
        populations:
            The population of every census region, in the order of the regions of the layer.
    """
    return [int(item['properties']['population']) for item in json.loads(_read_layer('census'))['features']]


class KauaiPopulationSystem(BaseSystem):
    """One agent per resident of the census regions of a map.

    The agents move between home, work, and favourite places. Every resident starts at a uniform point of its census
    region, its home, and has a facility of work and a favourite place drawn uniformly. It commutes between the three in
    a cycle of three steps. Its sentiment follows the rules of Zanbaka et al. in Carmichael et al. (2019 ch. 3 §4.3):
    the response to events (Eq. 5) and the interaction with a partner it chooses from its grid cell (Eqs. 1, 2, and 4),
    through `SentimentInteraction`. The default map is a synthetic island, and the occupations follow Table 1 of the
    chapter. This system leaves out the base security interactions (Eq. 7), physical security information, adverse
    agents, and the many favourite places and the weekly cycle of the chapter. The chapter gives the 15 partners, the
    grid of 1 km, and the event rate 0.05 of its example, and it gives no value of `CR`, the initial sentiments, the
    topic weights, or the demographics, which are choices of this system.

    The system has the group `residents` of the states `sentiment`, `home`, and `visits`, the work and the favourite
    place of every resident on `commute`, its topic weights and demographics on `sentiment`, and the region layers in
    its space, where every census region is the named region `census_<k>` that its residents start in.

    Args:
        populations:
            The number of residents of every census region, or `None` for the populations of the synthetic island.

        layers:
            The polygons of the layers `boundary`, `census`, `places`, and `facilities` in non-negative metric
            coordinates, or `None` for the synthetic island.

        n_topics:
            The number of topics.

        weighted_share:
            The share of residents that weight a topic above zero.

        events:
            The entries of the events as `(time, topic, weight)`, with the weight in `[-1, 1]`. Entries of one time
            form one event.

        convergence:
            The convergence parameter `CR` of every resident, in `mu = 1 - |a| CR`.

        event_rate:
            The convergence rate `mu` of the response to an event.

        cell_size:
            The side of the grid cells within which residents meet, in the units of the coordinates.

        partners:
            The largest number of residents drawn from the grid cell as possible partners, where 0 turns the interaction
            off.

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

    Raises:
        ValidationError:
            The populations do not name one number per census region.

    References:
        - Carmichael et al. 2019
    """

    _topics = ('agents', 'continuous space', 'region layers', 'census', 'sentiment')

    def __init__(
        self,
        *,
        populations: Sequence[int] | None = None,
        layers: Mapping[str, Sequence[Polygon]] | None = None,
        n_topics: int = 2,
        weighted_share: float = 0.5,
        events: Sequence[tuple[int, int, float]] = ((1, 0, 0.8),),
        convergence: float = 1.0,
        event_rate: float = 0.05,
        cell_size: float = 1000.0,
        partners: int = 15,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mean_sentiment', group='residents', variable='sentiment', kind='mean'),
        ),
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
        self.populations = populations
        self.layers = layers
        self.n_topics = n_topics
        self.weighted_share = weighted_share
        self.events = events
        self.convergence = convergence
        self.event_rate = event_rate
        self.cell_size = cell_size
        self.partners = partners

    @staticmethod
    def _get_weights(n_residents: int, n_topics: int, share: float, rng: np.random.Generator) -> np.ndarray:
        """Return the weight of every topic per resident.

        The weight is above zero for the given share of residents of every topic.
        """
        weights = np.zeros((n_residents, n_topics))
        n_weighted = round(share * n_residents)
        for topic in range(n_topics):
            weighted = rng.permutation(n_residents)[:n_weighted]
            weights[weighted, topic] = rng.uniform(MIN_WEIGHT, 1.0, n_weighted)
        return weights

    def _get_regions(self) -> tuple[Mapping[str, Sequence[Polygon]], Sequence[int]]:
        """Return the layers of the island and the population of every census region."""
        regions = load_island_layers() if self.layers is None else self.layers
        counts = load_island_populations() if self.populations is None else self.populations
        return regions, counts

    def _check(self) -> None:
        """Raise an error for populations that do not give one number per census region.

        Raises:
            ValidationError:
                The number of populations differs from the number of census regions.
        """
        super()._check()
        regions, counts = self._get_regions()
        if len(counts) != len(regions['census']):
            error_msg = (
                f'The populations {counts} of {type(self).__name__} need one number for each of the '
                f'{len(regions["census"])} census regions.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        regions, counts = self._get_regions()
        rng = check_random_state(self.random_state)
        census = np.repeat(np.arange(len(counts)), counts)
        size = len(census)
        shares = np.array(OCCUPATION_SHARES) / sum(OCCUPATION_SHARES)
        bounds = shapely.total_bounds([polygon for polygons in regions.values() for polygon in polygons])
        tracts = {f'census_{index}': polygon for index, polygon in enumerate(regions['census'])}
        layers = {layer: polygons for layer, polygons in regions.items() if layer != 'census'}
        space = ContinuousSpace(extent=(float(bounds[2]), float(bounds[3])), regions={**layers, **tracts})
        sentiment = rng.uniform(-0.2, 0.2, size)
        weights = self._get_weights(size, self.n_topics, self.weighted_share, rng)
        work = rng.integers(len(regions['facilities']), size=size).astype(float)
        favourite = rng.integers(len(regions['places']), size=size).astype(float)
        race = rng.integers(RACES, size=size).astype(float)
        gender = rng.integers(GENDERS, size=size).astype(float)
        occupation = rng.choice(len(shares), size=size, p=shares).astype(float)
        age = rng.uniform(0.0, OLDEST_AGE, size)
        residents = ResidentElement(
            'residents',
            sentiment=sentiment,
            home=np.full((size, 2), np.nan),
            values={'region': [f'census_{region}' for region in census.tolist()]},
            n_members=size,
            space=space,
        )
        interactions = [
            CommuteInteraction('commute', target='residents', work=work, favourite=favourite),
            PlaceVisitsInteraction('visits', target='residents'),
            SentimentInteraction(
                'sentiment',
                target='residents',
                events=self.events,
                convergence=self.convergence,
                event_rate=self.event_rate,
                cell_size=self.cell_size,
                partners=float(self.partners),
                race=race,
                gender=gender,
                occupation=occupation,
                age=age,
                weights=weights,
            ),
        ]
        return System(self.label, elements=[residents], interactions=interactions, space=space)


SYSTEM = 'kauai_population'

system = KauaiPopulationSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=30, observers=[observer])

# %%
# Where the residents stand
# -------------------------
# The residents gather in their homes, facilities, and favourite places in turn, a cycle of three steps. The mean
# sentiment shows how the population responds as a whole.

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for frame, label in zip((0, 1, 2), ('home', 'work', 'favourite'), strict=True):
    locations = trajectory.get_agents('residents', frame).locations
    axes[0].scatter(locations[:, 0], locations[:, 1], s=6, label=label)
axes[0].set_aspect('equal')
axes[0].set_title('One commuting cycle')
axes[0].legend()
axes[1].plot(trajectory.times, trajectory.get_values('mean_sentiment'))
axes[1].set_xlabel('step')
axes[1].set_ylabel('mean sentiment')
axes[1].set_title('Sentiment of the island')
plt.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the island layers load inside their boundary, residents
# live in their census regions and commute through their facilities and places, and the sentiments follow the
# equations of the chapter within their bounds.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with a fixed random state and its tuned settings."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _pair(first, second, **parameters):
    """Return a system of two residents at one point who meet, with a sentiment each and no topic in common."""
    space = ContinuousSpace(extent=(1000.0, 1000.0))
    weights = np.array([[1.0, 0.0], [0.0, 1.0]])
    residents = ResidentElement(
        'residents',
        sentiment=np.array([first, second]),
        home=np.full((2, 2), np.nan),
        values={'x': [500.0, 500.0], 'y': [500.0, 500.0]},
        n_members=2,
        space=space,
    )
    return System(
        elements=[residents],
        interactions=[SentimentInteraction('sentiment', target='residents', weights=weights, **parameters)],
    )


check_system(KauaiPopulationSystem(random_state=0))

layers = load_island_layers()
assert load_island_populations() == [100, 50, 0]
assert all(layers['boundary'][0].contains(polygon) for polygon in layers['census'] + layers['places'])
assert all(layers['boundary'][0].contains(polygon) for polygon in layers['facilities'])

census = layers['census']
homes_run = _run(KauaiPopulationSystem(populations=(100, 50, 0), random_state=0), 4)
start = homes_run.get_agents('residents', 0)
regions = [0] * 100 + [1] * 50
assert len(start.ids) == 150
assert all(census[region].contains(Point(point)) for region, point in zip(regions, start.locations, strict=True))
np.testing.assert_array_equal(homes_run.get_agents('residents', 4).values['home'], start.locations)
np.testing.assert_array_equal(homes_run.get_agents('residents', 3).locations, start.locations)

with expect_error(ValidationError, '3 census regions'):
    KauaiPopulationSystem(populations=(100, 50), random_state=0).prepare()

commuters = KauaiPopulationSystem(populations=(10, 5, 0), random_state=0)
params = commuters.prepare().system_.get_params()
commutes = _run(commuters, 6)
at_work, at_place = commutes.get_agents('residents', 1), commutes.get_agents('residents', 2)
assert all(
    layers['facilities'][int(work)].contains(Point(point))
    for work, point in zip(params['commute__work'], at_work.locations, strict=True)
)
assert all(
    layers['places'][int(place)].contains(Point(point))
    for place, point in zip(params['commute__favourite'], at_place.locations, strict=True)
)
assert commutes.get_agents('residents', 6).values['visits'].tolist() == [2.0] * 15

# The terms of the example of equation 6 of the chapter, which sums them to -0.2755 by a slip of sign.
lone = ResidentElement(
    'residents',
    sentiment=np.array([-0.3]),
    home=np.full((1, 2), np.nan),
    values={'x': [500.0], 'y': [500.0]},
    n_members=1,
    space=ContinuousSpace(extent=(1000.0, 1000.0)),
)
event = SentimentInteraction(
    'sentiment',
    target='residents',
    events=[(1, 0, 0.8), (1, 1, -0.1), (1, 2, 0.4), (1, 3, 0.1)],
    event_rate=0.05,
    weights=np.array([[0.5, 0.1, 0.0, 0.2]]),
)
sentiment = _run(System(elements=[lone], interactions=[event]), 1).get_agents('residents', 1).values['sentiment']
assert abs(sentiment[0] - (-0.3 + 0.0275 + 0.001 + 0.0 + 0.004)) <= 1e-6 * 0.2675

# Two partners converge by equation 4 of the chapter, in either order of the two interactions.
convergence = 0.5
end = _run(_pair(0.5, -0.5, convergence=convergence), 1).get_agents('residents', 1).values['sentiment']
expected = []
for order in ((0, 1), (1, 0)):
    values = [0.5, -0.5]
    for one in order:
        other = 1 - one
        mu_one, mu_other = 1 - abs(values[one]) * convergence, 1 - abs(values[other]) * convergence
        changes = mu_one * (values[other] - values[one]), mu_other * (values[one] - values[other])
        values[one], values[other] = values[one] + changes[0], values[other] + changes[1]
    expected.append(values)
assert any(np.allclose(end, values) for values in expected)

end = _run(_pair(1.0, 0.0, convergence=1.0), 1).get_agents('residents', 1).values['sentiment']
np.testing.assert_allclose(end, [1.0, 1.0])

apart = ResidentElement(
    'residents',
    sentiment=np.array([0.5, -0.5]),
    home=np.full((2, 2), np.nan),
    values={'x': [990.0, 1010.0], 'y': [500.0, 500.0]},
    n_members=2,
    space=ContinuousSpace(extent=(2000.0, 1000.0)),
)
cells = System(elements=[apart], interactions=[SentimentInteraction('sentiment', target='residents')])
np.testing.assert_array_equal(_run(cells, 3).get_agents('residents', 3).values['sentiment'], [0.5, -0.5])

informed = KauaiPopulationSystem(
    populations=(100, 50, 0),
    events=[(1, 0, 0.8)],
    event_rate=0.5,
    partners=0,
    random_state=0,
)
alone = _run(informed, 3)
start, end = alone.get_agents('residents', 0), alone.get_agents('residents', 3)
weighted = np.asarray(informed.prepare().system_.get_params()['sentiment__weights'])[start.members, 0] > 0
assert weighted.sum() == 75
assert end.values['sentiment'][weighted].mean() > start.values['sentiment'][weighted].mean() + 0.2
np.testing.assert_array_equal(end.values['sentiment'][~weighted], start.values['sentiment'][~weighted])
together = _run(
    KauaiPopulationSystem(populations=(100, 50, 0), events=[(1, 0, 0.8)], event_rate=0.5, random_state=0),
    6,
)
others = together.get_agents('residents', 6).values['sentiment'][~weighted]
assert others.mean() > start.values['sentiment'][~weighted].mean()

bounded = _run(
    KauaiPopulationSystem(populations=(20, 10, 0), events=[(1, 0, 1.0), (2, 1, -1.0)], event_rate=1.0, random_state=0),
    3,
)
for frame in (1, 2, 3):
    sentiment = bounded.get_agents('residents', frame).values['sentiment']
    assert sentiment.min() >= -1.0
    assert sentiment.max() <= 1.0

pair = _pair(1.0, 0.0, convergence=1.0)
assert pair.get_params()['sentiment__convergence'] == 1.0
end = _run(pair.set_params(sentiment__convergence=0.0), 1).get_agents('residents', 1).values['sentiment']
assert not np.allclose(end, [1.0, 1.0])

params = KauaiPopulationSystem(populations=(10, 5, 0), random_state=0).prepare().system_.get_params()
for name in ('sentiment__race', 'sentiment__gender', 'sentiment__occupation', 'sentiment__age'):
    assert np.shape(params[name]) == (15,)
assert params['visits__favourite'] == 'commute.favourite'
