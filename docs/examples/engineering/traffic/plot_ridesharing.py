"""
# Ridesharing

Thirty cabs serve riders who appear at random on a 30 by 30 city grid. When riders request trips a little faster than
the fleet can serve them, every cab stays busy, the queue of waiting riders keeps growing, and the mean wait climbs
step after step.
"""

# %%
# Every step new riders appear, 1.2 on average, at random cells with random destinations. A matching law pairs the
# waiting riders, the longest waiting first, with the nearest idle cabs, and every cab drives one block a step to its
# rider, collects the fare as a transfer, and drives the rider to its destination. The blueprint shows the number of
# waiting riders and the city, with the riders coloured by how long they have waited and the cabs by their task.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.agents import BirthDeathInteraction
from shared.general.matching import MatchingInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import transfer
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

RIDESHARING_SOLVER = MesaSolver(
    phases={'arrival': {'laws': ['arrival']}, 'dispatch': {'laws': ['dispatch']}, 'drive': {'laws': ['drive']}},
)
IDLE, PICKING_UP, DELIVERING = 0.0, 1.0, 2.0


@runtime_checkable
class CabView(AgentViewProtocol, Protocol):
    """View of a cab of the ridesharing system.

    Its states and parameters are attributes.
    """

    task: float
    target_x: float
    target_y: float
    destination_x: float
    destination_y: float
    rider: float
    seats: float
    money: float


@runtime_checkable
class RiderView(AgentViewProtocol, Protocol):
    """View of a rider of the ridesharing system, with its states as attributes."""

    destination_x: float
    destination_y: float
    waited: float
    seats: float
    money: float


class CabElement(Element):
    """Cab that drives a rider to its destination for a fare.

    It drives one block a step to its rider, collects the fare, and drives the rider to its destination, by the rule of
    `CabDrivingInteraction`.

    Args:
        label:
            The label of the agent or group.

        task:
            0 when idle, 1 on the way to a rider, and 2 on the way to a destination.

        target_x:
            The column of the cell the cab drives to.

        target_y:
            The row of the cell the cab drives to.

        destination_x:
            The column of the destination of the rider.

        destination_y:
            The row of the destination of the rider.

        rider:
            The id of the rider the cab is sent to.

        seats:
            The free seats of the cab, one when idle and zero on a trip.

        money:
            The fares the cab collected.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'task', 'color_range': (0.0, 2.0)})

    def __init__(
        self,
        label: str,
        *,
        task: Annotated[float, NN] = IDLE,
        target_x: Annotated[float, NN] = 0.0,
        target_y: Annotated[float, NN] = 0.0,
        destination_x: Annotated[float, NN] = 0.0,
        destination_y: Annotated[float, NN] = 0.0,
        rider: float = -1.0,
        seats: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        money: float = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.task = task
        self.target_x = target_x
        self.target_y = target_y
        self.destination_x = destination_x
        self.destination_y = destination_y
        self.rider = rider
        self.seats = seats
        self.money = money


class CabDrivingInteraction(Interaction):
    """Driving rule of the cabs of the ridesharing system.

    A cab drives one block a step to its rider, collects the fare, and drives the rider to its destination. The fare is
    a base fare plus a fare per block of the trip, paid as a transfer from rider to cab.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of cabs.

        riders:
            The path of the group of riders.

        base_fare:
            The fare of every trip.

        block_fare:
            The fare per block of a trip.

        phase:
            The phase the cabs drive in.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        riders: Role,
        base_fare: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        block_fare: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        phase: str = 'drive',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.riders = riders
        self.base_fare = base_fare
        self.block_fare = block_fare
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the driving rule of every cab.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=self._drive, label=self.phase)]

    def _pick_up(self, agent: CabView, system: SystemView) -> None:
        """Collect the fare of the rider, take it on board, and head for its destination."""
        rider = next(
            item for item in cast(list[RiderView], system.get_agents(self.riders)) if item.id == int(agent.rider)
        )
        destination = (int(agent.destination_x), int(agent.destination_y))
        blocks = CabDrivingInteraction._get_blocks(CabDrivingInteraction._get_cell(agent.location), destination)
        fare = self.base_fare + self.block_fare * blocks
        transfer(rider, agent, fare, 'money')
        rider.remove()
        new_target_x_value, new_target_y_value = destination
        agent.target_x = new_target_x_value
        agent.target_y = new_target_y_value
        agent.task = DELIVERING

    def _drive(self, agent: CabView, system: SystemView) -> None:
        """Drive one block toward the target, and pick up or drop off the rider there.

        Args:
            agent:
                The cab.

            system:
                The system.
        """
        if agent.task == IDLE:
            return
        x, y = CabDrivingInteraction._get_cell(agent.location)
        target = (int(agent.target_x), int(agent.target_y))
        if (x, y) != target:
            step = (int(np.sign(target[0] - x)), 0) if x != target[0] else (0, int(np.sign(target[1] - y)))
            agent.move_to((x + step[0], y + step[1]))
        if CabDrivingInteraction._get_cell(agent.location) != target:
            return
        if agent.task == PICKING_UP:
            self._pick_up(agent, system)
        else:
            agent.task = IDLE
            agent.seats = 1.0

    @staticmethod
    def _get_cell(location: object) -> tuple[int, int]:
        """Return the integer coordinates of a cell."""
        x, y = np.atleast_1d(np.asarray(location, dtype=float))[:2]
        return int(x), int(y)

    @staticmethod
    def _get_blocks(first: tuple[int, int], second: tuple[int, int]) -> int:
        """Return the number of blocks between two cells of the grid.

        It is the Manhattan distance.
        """
        return abs(first[0] - second[0]) + abs(first[1] - second[1])


class RiderElement(Element):
    """Rider who waits at a cell for a cab to a destination.

    It pays the fare when the cab picks it up.

    Args:
        label:
            The label of the agent or group.

        destination_x:
            The column of the destination.

        destination_y:
            The row of the destination.

        waited:
            The number of steps the rider has waited.

        seats:
            The seats the rider still requests, one until a cab is on its way and zero after.

        money:
            The money of the rider.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'waited'})

    def __init__(
        self,
        label: str,
        *,
        destination_x: Annotated[float, NN] = 0.0,
        destination_y: Annotated[float, NN] = 0.0,
        waited: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        seats: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        money: float = 100.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.destination_x = destination_x
        self.destination_y = destination_y
        self.waited = waited
        self.seats = seats
        self.money = money


class ArrivalInteraction(BirthDeathInteraction):
    """Arrival of new riders at random cells with random destinations.

    It is a life cycle of arrivals only. Every step a Poisson number of riders, with mean `demand`, appear at random
    cells with random destinations.

    Args:
        label:
            The label of the arrivals.

        target:
            The path of the group of riders.

        demand:
            The mean number of new riders in a step.

        width:
            The number of columns of the grid.

        height:
            The number of rows of the grid.

        phase:
            The phase the riders arrive in.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        demand: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        width: int = 30,
        height: int = 30,
        phase: str = 'arrival',
    ) -> None:
        super().__init__(
            label,
            target=target,
            placement=self._place,
            values=self._destine,
            arrival=self._expect,
            phase=phase,
        )
        self.demand = demand
        self.width = width
        self.height = height

    def _expect(self, system: SystemView) -> float:
        """Return the mean number of new riders in a step.

        Args:
            system:
                The system view of the arrivals.

        Returns:
            demand:
                The demand.
        """
        return system.get_parameter('demand')

    def _place(self, agent: RiderView | None, system: SystemView) -> tuple[int, int]:
        """Return a random cell of the grid for a new rider.

        Args:
            agent:
                The parent, `None` for an arrival.

            system:
                The system view of the arrivals.

        Returns:
            cell:
                The coordinates of the cell.
        """
        x, y = system.random_state.integers((self.width, self.height))
        return int(x), int(y)

    def _destine(self, agent: RiderView | None, system: SystemView) -> dict[str, object]:
        """Return a random destination on the grid for a new rider.

        Args:
            agent:
                The parent, `None` for an arrival.

            system:
                The system view of the arrivals.

        Returns:
            values:
                The coordinates of the destination by state name.
        """
        to_x, to_y = system.random_state.integers((self.width, self.height))
        return {'destination_x': float(to_x), 'destination_y': float(to_y)}


def _get_busy(agent: CabView) -> float:
    """Return one for a cab on a trip and zero for an idle cab."""
    return float(agent.task != IDLE)


class RidesharingSystem(BaseSystem):
    """Riders who request trips on a city grid and cabs sent to them.

    A stable matching sends the cabs. Every step new riders appear at random cells with random destinations, and the
    dispatch matches the waiting riders with the idle cabs by a stable matching in which riders prefer nearer cabs and
    cabs prefer riders who waited longer. Every cab drives one block a step to its rider, collects the fare, and drives
    the rider to its destination. While the demand stays below the trips the fleet can serve, riders wait about as long
    as a cab takes to reach them. As the demand approaches that capacity, every cab is busy, the queue of waiting riders
    grows, and the waiting time rises steeply, as in a queue near saturation.

    The system has the groups `riders` and `cabs`, the arrivals `arrival`, and the matching `dispatch`.

    Args:
        n_cabs:
            The number of cabs.

        demand:
            The mean number of new riders in a step.

        shape:
            The number of columns and rows of the grid.

        base_fare:
            The fare of every trip.

        block_fare:
            The fare per block of a trip.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Carmichael and Hadzikadic 2019 ch. 7
    """

    _topics = ('ridesharing', 'agents', 'matching', 'queues', 'grid')
    _observables = (
        Observable('queue', group='riders', variable='waited', kind='count'),
        Observable('mean_wait', group='riders', variable='waited', kind='mean'),
        Observable('utilisation', _get_busy, group='cabs', kind='mean'),
    )

    def __init__(
        self,
        *,
        n_cabs: int = 30,
        demand: float = 1.0,
        shape: Sequence[int] = (30, 30),
        base_fare: float = 2.0,
        block_fare: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = RIDESHARING_SOLVER,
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
        self.n_cabs = n_cabs
        self.demand = demand
        self.shape = shape
        self.base_fare = base_fare
        self.block_fare = block_fare

    @staticmethod
    def _wait(agent: RiderView, system: SystemView) -> None:
        """Count one more step of waiting of a rider."""
        agent.waited += 1.0

    @staticmethod
    def _get_nearness(rider: object, cab: object) -> float:
        """Return the preference of a rider for a cab, higher for a cab fewer blocks away."""
        if not isinstance(rider, RiderView) or not isinstance(cab, CabView):
            error_msg = f'A rider ranks cabs, but got {rider!r} and {cab!r}.'
            raise ValidationError(error_msg)
        cells = CabDrivingInteraction._get_cell(rider.location), CabDrivingInteraction._get_cell(cab.location)
        return -float(CabDrivingInteraction._get_blocks(*cells))

    @staticmethod
    def _get_patience(cab: object, rider: object) -> float:
        """Return the preference of a cab for a rider.

        It is higher for a rider who waited longer.
        """
        if not isinstance(rider, RiderView):
            error_msg = f'A cab ranks riders, but got {rider!r}.'
            raise ValidationError(error_msg)
        return rider.waited

    @staticmethod
    def _dispatch(requester: object, provider: object, **kwargs: object) -> None:
        """Send the cab of a ride to its rider."""
        del kwargs
        rider, cab = requester, provider
        if not isinstance(rider, RiderView) or not isinstance(cab, CabView):
            error_msg = f'A ride matches a rider with a cab, but got {rider!r} and {cab!r}.'
            raise ValidationError(error_msg)
        new_target_x_value, new_target_y_value = CabDrivingInteraction._get_cell(rider.location)
        cab.target_x = new_target_x_value
        cab.target_y = new_target_y_value
        new_destination_x, new_destination_y = rider.destination_x, rider.destination_y
        cab.destination_x = new_destination_x
        cab.destination_y = new_destination_y
        cab.rider = float(rider.id)
        cab.task = PICKING_UP

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        cells = rng.integers((self.shape[0], self.shape[1]), size=(self.n_cabs + 1, 2))
        grid = LatticeSpace((self.shape[0], self.shape[1]), boundary='fixed', metric='manhattan')
        riders = RiderElement(
            'riders',
            destination_x=float(rng.integers(self.shape[0])),
            destination_y=float(rng.integers(self.shape[1])),
            values={'x': [int(cells[0, 0])], 'y': [int(cells[0, 1])]},
            n_members=1,
            space=grid,
        )
        cabs = CabElement(
            'cabs',
            values={'x': cells[1:, 0].astype(int), 'y': cells[1:, 1].astype(int)},
            n_members=self.n_cabs,
            space=grid,
        )
        return System(
            self.label,
            elements=[riders, cabs],
            interactions=[
                ArrivalInteraction(
                    'arrival',
                    target='riders',
                    demand=self.demand,
                    width=self.shape[0],
                    height=self.shape[1],
                ),
                Interaction(
                    'waiting',
                    roles={'target': 'riders'},
                    laws=lambda s: [DynamicLaw(target=s.target, update=self._wait, label='drive')],
                ),
                MatchingInteraction(
                    'dispatch',
                    requesters='riders',
                    providers='cabs',
                    rule='stable',
                    rule_params={
                        'requester_preference': self._get_nearness,
                        'provider_preference': self._get_patience,
                    },
                    quantity='seats',
                    phase='dispatch',
                    on_match=self._dispatch,
                ),
                CabDrivingInteraction(
                    'drive',
                    target='cabs',
                    riders='riders',
                    base_fare=self.base_fare,
                    block_fare=self.block_fare,
                ),
            ],
            space=grid,
        )


SYSTEM = 'ridesharing'
STEPS = 200

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
queue = rrb.TimeSeriesView(origin='/queue', name='waiting riders', axis_x=rrb.TimeAxis(view_range=whole_run))
city = rrb.Spatial2DView(
    origin='/',
    contents=['/riders/**', '/cabs/**'],
    name='city',
    overrides={
        'riders': rr.Points2D.from_fields(radii=0.35).visualizer(),
        'cabs': rr.Points2D.from_fields(radii=0.6).visualizer(),
    },
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(queue, city, column_shares=[3, 2]),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = RidesharingSystem(demand=1.2, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Waiting near saturation
# -----------------------
# A trip takes the cab to the rider and on to a random destination, about 20 blocks on a 30 by 30 grid, plus the
# drive to the rider, so 30 cabs serve about one rider a step. Below that demand the cabs are often idle and riders
# wait about as long as the nearest cab takes to reach them. Near and above it, as in a queue near saturation, the
# utilisation of the fleet should approach one and the mean wait should rise steeply (Carmichael and Hadzikadic 2019
# ch. 7).

demands = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
waits, utilisations = [], []
for demand in demands:
    system = RidesharingSystem(demand=demand, random_state=0)
    run = system.prepare().simulate(horizon=STEPS)
    waits.append(np.nanmean(run.get_values('mean_wait')[STEPS // 2 :]))
    utilisations.append(run.get_values('utilisation')[STEPS // 2 :].mean())
fig, (wait, busy) = plt.subplots(1, 2, figsize=(11, 4))
wait.plot(demands, waits, marker='o')
wait.set_xlabel('new riders per step')
wait.set_ylabel('mean wait of the waiting riders, in steps')
wait.set_title('Waits rise steeply near saturation')
busy.plot(demands, utilisations, marker='o', color='C1')
busy.axhline(1.0, color='grey', linestyle=':')
busy.set_xlabel('new riders per step')
busy.set_ylabel('share of busy cabs')
busy.set_title('The fleet saturates')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, riders wait far longer and every cab is busy once the
# demand exceeds what the fleet serves, and the ranks of riders and cabs reject values of another kind.

check_system(RidesharingSystem(demand=1.2, random_state=0))

# Check that riders wait far longer and every cab is busy once the demand exceeds what the fleet serves.
calm = RidesharingSystem(demand=0.3, random_state=0).prepare().simulate(horizon=150)
rush = RidesharingSystem(demand=1.2, random_state=0).prepare().simulate(horizon=150)
assert np.nanmean(rush.get_values('mean_wait')[100:]) > 5 * np.nanmean(calm.get_values('mean_wait')[100:])
assert rush.get_values('utilisation')[100:].mean() > 0.9 > calm.get_values('utilisation')[100:].mean()
assert rush.get_values('queue')[-1] > calm.get_values('queue')[-1]

# Check that the ranks of riders and cabs reject values that are not riders and cabs.
with expect_error(ValidationError, 'A rider ranks cabs'):
    RidesharingSystem(random_state=0)._get_nearness(1, 2)
with expect_error(ValidationError, 'A cab ranks riders'):
    RidesharingSystem(random_state=0)._get_patience(1, 2)
