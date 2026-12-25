"""
# Brothel movement

Trafficking victims are held in a few brothels and moved between them every month, while free women travel on their
own. The crowded brothels leave a trace that investigators can look for: their quarterly energy bills stand far above
those of ordinary houses.
"""

# %%
# The example builds `TraffickingSystem` on a 30 by 30 grid of three cities with 40 houses, 3 brothels, 12
# victims, and 30 free women, and runs for one year, one step per day. The default blueprint shows the premises and the
# women, with brothels and victims bright and houses and free women dark: the bright points are the few brothel cells
# where all the victims are held.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import SpaceError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, PerMember, Role, check_random_state

MONTH = 30


QUARTER = 90


DAILY = 'default'


MONTHLY = 'trafficking'


BILLING = 'billing'


QUARTERLY = 'quarter'


@runtime_checkable
class PremisesView(AgentViewProtocol, Protocol):
    """View of a premises of the trafficking system.

    Its states and parameters are attributes.
    """

    bills: float
    last_bills: float
    day: float


class PremisesElement(Element):
    """House or brothel of the brothel movement system.

    Its energy bills grow with the people inside. Every day the bills grow by `1 / (1 + exp(x0 - n))` for the `n` people
    in the premises' cell, and every quarter they are recorded and reset. In `TraffickingSystem`, maps of the bills read
    the counts of the women by cell every day, and maps in a phase of a period of 90 days record and reset them. The
    bills hold the midpoint `x0` of every premises as `efficiency`.

    Args:
        label:
            The label of the agent or group.

        bills:
            The bills of the current quarter.

        last_bills:
            The bills of the last full quarter.

        day:
            The number of days run.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        bills: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        last_bills: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        day: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.bills = bills
        self.last_bills = last_bills
        self.day = day


class TravellerView(AgentViewProtocol, Protocol):
    """View of a woman of the trafficking system.

    Its states and parameters are attributes.
    """

    trips: float


class TravellerElement(Element):
    """Woman of the brothel movement system.

    She is a trafficking victim, or a woman who travels freely, as the movements hold.

    Args:
        label:
            The label of the agent or group.

        trips:
            The number of train trips between cities.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        trips: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.trips = trips


class DailyMovementsInteraction(Interaction):
    """Movements of the women of the brothel movement system.

    Every day one random free woman moves to a random cell of a random city, and in the steps of the phase
    `victims_phase` the traffickers move a random number of the victims of every brothel to random brothels. A move
    between cities counts as a train trip. The cities are vertical bands of equal width of the grid. The movements hold
    which premises are brothels and which women are victims, and a drawing colours them by it, such as
    `color_by='day.victim'`.

    Args:
        label:
            The label of the interaction.

        women:
            The path of the group of travellers.

        premises:
            The path of the group of premises, whose brothels the victims move between.

        n_cities:
            The number of cities, vertical bands of equal width.

        phase:
            The phase of the step the free woman moves in, or `''` for the default phase.

        victims_phase:
            The phase of the step the victims move in, or `''` for the default phase.

        brothel:
            Whether every premises is a brothel, 1, or a house, 0.

        victim:
            Whether every woman is a trafficking victim, 1, or not, 0.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        women: Role,
        premises: Role,
        n_cities: int = 3,
        phase: str = '',
        victims_phase: str = '',
        brothel: Annotated[npt.ArrayLike, PerMember('premises'), FiniteEnumeratedSet([0, 1])] = 0.0,
        victim: Annotated[npt.ArrayLike, PerMember('women'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(label)
        self.women = women
        self.premises = premises
        self.n_cities = n_cities
        self.phase = phase
        self.victims_phase = victims_phase
        self.brothel = brothel
        self.victim = victim

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rules of the free women and of the victims as rules of the system, in their phases.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context, update=self._move_free, label=self.phase),
            DynamicLaw(target=context, update=self._move_victims, label=self.victims_phase),
        ]

    def _get_city(self, location: object, width: int) -> int:
        """Return the city of a cell of a grid of a given width."""
        return DailyMovementsInteraction._get_cell(location)[0] * self.n_cities // width

    @staticmethod
    def _get_shape(system: SystemView) -> tuple[int, int]:
        """Return the width and the height of the grid of the system."""
        dimensions = system.dimensions
        if dimensions is None:
            error_msg = 'The trafficking system runs on a grid, and its agents live in no space.'
            raise SpaceError(error_msg)
        width, height = dimensions
        return int(width), int(height)

    def _travel(self, woman: TravellerView, cell: tuple[int, int], width: int) -> None:
        """Move a woman to a cell and count a trip when the city changes."""
        if self._get_city(cell, width) != self._get_city(woman.location, width):
            woman.trips += 1
        woman.move_to(cell)

    def _move_free(self, system: SystemView) -> None:
        """Move a random free woman to a random cell of a random city.

        Args:
            system:
                The system.
        """
        women = cast(list[TravellerView], system.get_agents('women'))
        free = [woman for woman in women if not system.get_parameter('victim', woman)]
        if not free:
            return
        width, height = self._get_shape(system)
        city = int(system.random_state.integers(self.n_cities))
        start, stop = city * width // self.n_cities, (city + 1) * width // self.n_cities
        cell = (int(system.random_state.integers(start, stop)), int(system.random_state.integers(height)))
        self._travel(free[int(system.random_state.integers(len(free)))], cell, width)

    def _move_victims(self, system: SystemView) -> None:
        """Move a random number of the victims of every brothel to random brothels.

        Args:
            system:
                The system.
        """
        women = cast(list[TravellerView], system.get_agents('women'))
        brothels = [
            DailyMovementsInteraction._get_cell(place.location)
            for place in system.get_agents('premises')
            if system.get_parameter('brothel', place)
        ]
        width = self._get_shape(system)[0]
        for brothel in brothels:
            victims = [
                woman
                for woman in women
                if system.get_parameter('victim', woman)
                and DailyMovementsInteraction._get_cell(woman.location) == brothel
            ]
            moved = system.random_state.permutation(len(victims))[: int(system.random_state.integers(len(victims) + 1))]
            for index in moved:
                self._travel(victims[index], brothels[int(system.random_state.integers(len(brothels)))], width)

    @staticmethod
    def _get_cell(location: object) -> tuple[int, int]:
        """Return a grid location as a tuple of integers."""
        column, row = (int(item) for item in np.ravel(np.asarray(location)))
        return column, row


class TraffickingSystem(BaseSystem):
    """The brothel movement system.

    Victims moved between brothels leave traces in bills and train trips. The system has the groups `premises` and
    `women`, and the interaction `bills`, which holds the midpoint `efficiency` of the bills of every premises.

    Args:
        shape:
            The number of columns and rows of the grid.

        n_cities:
            The number of cities, vertical bands of equal width.

        n_houses:
            The number of houses.

        n_brothels:
            The number of brothels.

        n_victims:
            The number of victims, spread over the brothels.

        n_free:
            The number of women who travel freely.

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
        - Chesney 2021
    """

    _topics = ('trafficking', 'agents', 'grid', 'crime')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (30, 30),
        n_cities: int = 3,
        n_houses: int = 40,
        n_brothels: int = 3,
        n_victims: int = 12,
        n_free: int = 30,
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
        self.n_cities = n_cities
        self.n_houses = n_houses
        self.n_brothels = n_brothels
        self.n_victims = n_victims
        self.n_free = n_free

    @staticmethod
    def _add_bills(system: SystemViewProtocol) -> None:
        """Count a day at every premises and add to its bills the growth `1 / (1 + exp(x0 - n))` for the `n` inside."""
        places = [place for place in system.get_agents('premises') if isinstance(place, PremisesView)]
        for place in places:
            place.day = place.day + 1.0
        occupancy = system.get_occupancy('women')
        heat = [
            float(1 / (1 + np.exp(system.get_parameter('efficiency', place) - occupancy.get(place.location_key, 0))))
            for place in places
        ]
        for place, growth in zip(places, heat, strict=True):
            place.bills = place.bills + growth

    @staticmethod
    def _close_quarter(system: SystemViewProtocol) -> None:
        """Record the bills of the quarter that ends at every premises and start the next quarter at zero."""
        places = [place for place in system.get_agents('premises') if isinstance(place, PremisesView)]
        for place in places:
            place.last_bills = float(place.bills)
        for place in places:
            place.bills = 0.0

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        n_places = self.n_houses + self.n_brothels
        cells = rng.permutation(self.shape[0] * self.shape[1])[:n_places]
        places = [(int(cell % self.shape[0]), int(cell // self.shape[0])) for cell in cells]
        brothel = (np.arange(n_places) >= self.n_houses).astype(float)
        space = LatticeSpace((self.shape[0], self.shape[1]), boundary='fixed')
        x, y = np.array(places).T
        efficiency = rng.uniform(0, 3, n_places)
        premises = PremisesElement(
            'premises',
            values={'x': x, 'y': y},
            n_members=n_places,
            space=space,
        )
        homes = [places[self.n_houses + index % self.n_brothels] for index in range(self.n_victims)]
        homes += [(int(rng.integers(self.shape[0])), int(rng.integers(self.shape[1]))) for _ in range(self.n_free)]
        victim = (np.arange(self.n_victims + self.n_free) < self.n_victims).astype(float)
        x, y = np.array(homes).T
        women = TravellerElement(
            'women',
            values={'x': x, 'y': y},
            n_members=self.n_victims + self.n_free,
            space=space,
        )
        day = DailyMovementsInteraction(
            'day',
            women='women',
            premises='premises',
            n_cities=self.n_cities,
            phase=DAILY,
            victims_phase=MONTHLY,
            brothel=brothel,
            victim=victim,
        )
        bills = [
            Interaction(
                'bills',
                roles={'premises': 'premises', 'women': 'women'},
                params={'efficiency': efficiency},
                per_member={'efficiency': 'premises'},
                laws=lambda s: [
                    DynamicLaw(target=s, update=self._add_bills, label=BILLING),
                    DynamicLaw(target=s, update=self._close_quarter, label=QUARTERLY),
                ],
            ),
        ]
        phases: dict[str, dict[str, object]] = {
            DAILY: {'laws': [DAILY], 'activation': 'sequential'},
            MONTHLY: {'laws': [MONTHLY], 'activation': 'sequential', 'period': MONTH},
            BILLING: {'laws': [BILLING], 'activation': 'sequential'},
            QUARTERLY: {'laws': [QUARTERLY], 'activation': 'sequential', 'period': QUARTER},
        }
        return System(
            self.label,
            elements=[premises, women],
            interactions=[day, *bills],
            space=space,
            solver=MesaSolver(phases=phases),
        )


SYSTEM = 'trafficking'

system = TraffickingSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(361.0))

# %%
# Traces in the bills
# -------------------
# The bills of a premises grow with the number of people inside, so after every quarter the recorded bills of the three
# brothels should stand well above those of the houses, where at most a few free women stay.

quarters = [90, 180, 270, 360]
fig, ax = plt.subplots(figsize=(7, 4.5))
for index, day in enumerate(quarters):
    frame = int(np.argmin(np.abs(trajectory.times - day)))
    premises = trajectory.get_agents('premises', frame).values
    brothel = np.asarray(trajectory.get_values('day.brothel')[frame]) > 0
    bills = np.asarray(premises['last_bills'])
    jitter = np.random.default_rng(index).uniform(-0.15, 0.15, len(bills))
    ax.plot(index + jitter[~brothel], bills[~brothel], '.', color='C0', label='houses' if index == 0 else None)
    ax.plot(index + jitter[brothel], bills[brothel], 'o', color='C3', label='brothels' if index == 0 else None)
ax.set_xticks(range(len(quarters)), labels=[f'quarter {quarter // 90}' for quarter in quarters])
ax.set_ylabel('energy bills of the last quarter')
ax.set_title('Brothels stand out in the energy bills')
ax.legend(loc='center right')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the daily interaction reads both groups through roles and
# matches a recorded run, and victims stay in brothels, which run higher bills than houses.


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


TRAFFICKING_TRIPS = '210002022212131123123131102321211124232231'
TRAFFICKING_BILLS = (
    '15.39067 17.901823 30.5131 8.432013 37.175629 29.030561 7.355628 18.482139 6.048363 12.712 7.820885 '
    '32.673267 25.123793 21.972537 16.653185 17.55624 7.035796 33.565717 7.003061 5.844644 39.924158 44.366192 '
    '26.418483 20.797019 4.643588 40.438545 7.879553 17.431179 36.342778 22.506267 21.764179 29.253357 26.328384 '
    '19.891423 4.752967 18.14027 4.919435 42.940525 40.552128 43.123515 82.435316 88.269587 54.87078 '
)


check_system(TraffickingSystem(random_state=0))

composite = TraffickingSystem(random_state=0).prepare().system_
day = composite.interactions[0]
assert (day.women, day.premises) == ('women', 'premises')
assert not {'width', 'height'} & set(day.get_params())
recorded = _run(composite, 90)
assert ''.join(str(int(trips)) for trips in recorded.get_agents('women', 90).values['trips']) == TRAFFICKING_TRIPS
bills = np.asarray(TRAFFICKING_BILLS.split(), dtype=float)
np.testing.assert_allclose(recorded.get_agents('premises', 90).values['last_bills'], bills, atol=1e-6)

prepared = TraffickingSystem(random_state=0).prepare()
params = prepared.system_.get_params()
half_year = _run(prepared, 180)
premises, women = half_year.get_agents('premises', 180), half_year.get_agents('women', 180)
brothels = np.asarray(params['day__brothel'])[premises.members] > 0
cells = {tuple(location) for location in premises.locations[brothels].tolist()}
victims = women.locations[np.asarray(params['day__victim'])[women.members] > 0].tolist()
assert all(tuple(location) in cells for location in victims)
assert premises.values['last_bills'][brothels].mean() > premises.values['last_bills'][~brothels].mean()
