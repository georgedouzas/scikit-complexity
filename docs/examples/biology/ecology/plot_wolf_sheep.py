"""
# Wolf and sheep

Sheep graze and wolves hunt the sheep on a field of regrowing grass. The populations rise and fall in turn, and the
grass is eaten down to dark patches where the sheep gather.
"""

# %%
# The three groups share one 2D view of the 30 by 30 grid: grass from eaten (purple) to grown (yellow), sheep in white,
# and wolves in red. The time series below it count the sheep and the wolves, which oscillate in turn.

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.agents import BirthDeathInteraction, MovementInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, NetworkSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

GROWN_SHARE = 0.5


@runtime_checkable
class GrassView(AgentViewProtocol, Protocol):
    """View of a patch of grass, with its states and parameters as attributes.

    The rules of `GrassElement` read them with checked types.
    """

    grown: float
    countdown: float


class GrassElement(Element):
    """Grass patch that regrows a fixed number of steps after it is eaten, by `GrassRegrowthInteraction`.

    Args:
        label:
            The label of the agent or group.

        grown:
            Whether the grass is grown, 1 or 0.

        countdown:
            The steps left until the grass is grown again.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the grid.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.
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
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.grown = grown
        self.countdown = countdown


class GrassRegrowthInteraction(Interaction):
    """Regrowth of eaten grass, which counts down its steps and grows back when the countdown ends.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the grass patches.

        regrowth:
            The number of steps the grass takes to regrow.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        regrowth: Annotated[float, RealSet.open(0, oo)] = 30.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.regrowth = regrowth

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the regrowth rule of every patch.

        Args:
            context:
                The namespace of the patches.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=self._regrow)]

    def _regrow(self, agent: GrassView, system: SystemView) -> None:
        """Count down eaten grass and grow it back when the countdown ends.

        Args:
            agent:
                The patch.

            system:
                The system.
        """
        if agent.grown:
            return
        agent.countdown -= 1
        if agent.countdown <= 0:
            agent.grown = 1.0
            agent.countdown = system.get_parameter('regrowth')


@runtime_checkable
class SheepView(AgentViewProtocol, Protocol):
    """View of a sheep, with its states and parameters as attributes.

    The rules of `SheepElement` read them with checked types.
    """

    energy: float


class SheepElement(Element):
    """Sheep that wanders, eats grown grass, reproduces, and dies without energy.

    In its own activation, a sheep wanders to a neighbouring cell at a cost of one unit of energy, eats the grown grass
    of its cell, and dies below zero energy or gives birth with the probability `reproduction` of its life, splitting
    its energy with the lamb, by member interactions.

    Args:
        label:
            The label of the agent or group.

        energy:
            The initial energy.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the grid.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.
    """

    _visual = ('agents', {'radius': 0.3})

    def __init__(
        self,
        label: str,
        *,
        energy: object = 8.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.energy = energy


@runtime_checkable
class WolfView(AgentViewProtocol, Protocol):
    """View of a wolf, with its states and parameters as attributes.

    The rules of `WolfElement` read them with checked types.
    """

    energy: float


class WolfElement(Element):
    """Wolf that wanders, eats a sheep, reproduces, and dies without energy.

    In its own activation, a wolf wanders to a neighbouring cell at a cost of one unit of energy, eats and removes one
    random sheep of its cell, and dies below zero energy or gives birth with the probability `reproduction` of its
    life, by member interactions.

    Args:
        label:
            The label of the agent or group.

        energy:
            The initial energy.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the grid.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.
    """

    _visual = ('agents', {'radius': 0.35})

    def __init__(
        self,
        label: str,
        *,
        energy: object = 20.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.energy = energy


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

        sheep_gain:
            The energy a sheep gains from grown grass.

        sheep_reproduction:
            The probability that a sheep reproduces at every step.

        wolf_gain:
            The energy a wolf gains from a sheep.

        wolf_reproduction:
            The probability that a wolf reproduces at every step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial grass state.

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
        - Wilensky 1997
    """

    _topics = ('predator-prey', 'agents', 'grid')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (20, 20),
        sheep: int = 100,
        wolves: int = 25,
        regrowth: Annotated[float, RealSet.open(0, oo)] = 30.0,
        sheep_gain: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
        sheep_reproduction: Annotated[float, RealSet.closed(0, 1)] = 0.04,
        wolf_gain: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        wolf_reproduction: Annotated[float, RealSet.closed(0, 1)] = 0.05,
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
        self.sheep = sheep
        self.wolves = wolves
        self.regrowth = regrowth
        self.sheep_gain = sheep_gain
        self.sheep_reproduction = sheep_reproduction
        self.wolf_gain = wolf_gain
        self.wolf_reproduction = wolf_reproduction

    @staticmethod
    def _get_gain(food: AgentViewProtocol, animal: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the energy `gain` of the eating of an animal, which it draws from its food."""
        return system.get_parameter('gain') if isinstance(animal, SheepView | WolfView) else 0.0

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
        """Return the probability `reproduction` of the life of an animal, that it gives birth in a step."""
        return system.get_parameter('reproduction') if isinstance(animal, SheepView | WolfView) else 0.0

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
        gain: float,
        reproduction: float,
    ) -> list[MovementInteraction | Interaction | BirthDeathInteraction]:
        """Return the member interactions of an animal.

        An animal wanders at a unit cost of energy, eats in its cell with the energy `gain`, and lives with the
        probability `reproduction` of giving birth.
        """
        eat = partial(self._feed, food=food, removed=removed)
        eating = Interaction(
            f'{group}_eating',
            roles={'target': group},
            laws=lambda s: [DynamicLaw(target=s.target, update=eat)],
            params={'gain': gain},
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
                params={'reproduction': reproduction},
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the wolf and sheep predation system."""
        rng = check_random_state(self.random_state)
        cells = [(column, row) for column in range(self.shape[0]) for row in range(self.shape[1])]
        grown = (rng.random(len(cells)) < GROWN_SHARE).astype(float)
        countdown = np.where(grown > 0, self.regrowth, rng.uniform(0, self.regrowth, len(cells)))
        space = LatticeSpace(self.shape, boundary='periodic')
        grass = GrassElement(
            'grass',
            grown=grown,
            countdown=countdown,
            values={'x': [cell[0] for cell in cells], 'y': [cell[1] for cell in cells]},
            n_members=len(cells),
            space=space,
        )
        return System(
            self.label,
            elements=[
                grass,
                SheepElement('sheep', n_members=self.sheep, space=space),
                WolfElement('wolves', n_members=self.wolves, space=space),
            ],
            interactions=[
                GrassRegrowthInteraction('regrowth', target='grass', regrowth=self.regrowth),
                *self._get_animal('sheep', 'grass', False, self.sheep_gain, self.sheep_reproduction),
                *self._get_animal('wolves', 'sheep', True, self.wolf_gain, self.wolf_reproduction),
            ],
        )


SYSTEM = 'wolf_sheep'

whole = rrb.TimeRangeBoundary.infinite()
agents = rrb.Spatial2DView(
    origin='/',
    contents=['/grass/**', '/sheep/**', '/wolves/**'],
    name='field',
    overrides={
        'grass': rr.Points2D.from_fields(radii=0.3).visualizer(),
        'sheep': rr.Points2D.from_fields(colors=[240, 240, 240], radii=0.45).visualizer(),
        'wolves': rr.Points2D.from_fields(colors=[230, 50, 50], radii=0.6).visualizer(),
    },
)
counts = rrb.TimeSeriesView(
    origin='/reporters',
    contents=['/reporters/sheep.count', '/reporters/wolves.count'],
    name='sheep and wolves',
    defaults=[rr.SeriesLines.from_fields(widths=2.5)],
    overrides={
        'reporters/sheep.count': rr.SeriesLines.from_fields(colors=[240, 240, 240]).visualizer(),
        'reporters/wolves.count': rr.SeriesLines.from_fields(colors=[230, 50, 50]).visualizer(),
    },
    axis_x=rrb.TimeAxis(view_range=rrb.TimeRange(start=whole, end=whole)),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(agents, counts, row_shares=[2, 1]),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = (
    WolfSheepSystem(shape=(30, 30), sheep=200, wolves=20, regrowth=20.0, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=300)
)

# %%
# Populations over time
# ---------------------
# The counts should oscillate out of phase, as in the Lotka-Volterra system: wolves increase after the sheep peak,
# and the sheep recover after the wolves decline. The grass, regrowing in 20 steps, keeps the sheep from growing
# without bound.

times = trajectory.times
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(times, trajectory.get_values('sheep.count'), label='sheep')
ax.plot(times, trajectory.get_values('wolves.count'), label='wolves', color='tab:red')
ax.set_xlabel('step')
ax.set_ylabel('number of agents')
ax.set_title('Sheep and wolves oscillate in turn')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the populations change and never grow without reproduction,
# and the birth and death of agents behaves as it must.

check_system(WolfSheepSystem(shape=(30, 30), sheep=200, wolves=20, regrowth=20.0, random_state=0))

# Check that the wolf and sheep counts change over 100 steps and are reported every frame.
trajectory = WolfSheepSystem(shape=(20, 20), random_state=0).prepare().simulate(horizon=100)
for group in ('sheep', 'wolves'):
    counts = trajectory.get_values(f'{group}.count')
    assert len(counts) == 101
    assert len(set(counts.tolist())) > 1
assert set(trajectory.get_values('grass.count').tolist()) == {400.0}

# Check that with no reproduction, held by the lives of the animals, neither count ever grows.
system = WolfSheepSystem(shape=(10, 10), sheep_reproduction=0.0, wolf_reproduction=0.0, random_state=0)
assert system.prepare().system_.get_params()['wolves_life__reproduction'] == 0.0
trajectory = system.simulate(horizon=30)
for group in ('sheep', 'wolves'):
    assert (trajectory.get_values(f'{group}.count')[1:] <= trajectory.get_values(f'{group}.count')[:-1]).all()

# The birth and death of agents behaves as it must: births, deaths, offspring, and the checks of its arguments.


LATTICE = LatticeSpace((3, 3))


@runtime_checkable
class CellView(AgentViewProtocol, Protocol):
    """View of a cell, with its resource."""

    resource: float


class ForagerView(AgentViewProtocol, Protocol):
    """View of a forager, with its reserve."""

    reserve: float


class ReserveElement(Element):
    """Members that hold a reserve and a trait, with places given as values named after the axes of their space."""

    def __init__(
        self,
        label: str,
        *,
        reserve: object = 0.0,
        trait: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
        values: dict[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.reserve = reserve
        self.trait = trait


def _places(space: BaseSpace, places: object) -> dict[str, object]:
    """Return the values named after the axes of a space that place members.

    A list gives one place per member, and a single cell or node places every member there.
    """
    axes = space.prepare().axes_
    if isinstance(places, list):
        points = [place if isinstance(place, tuple) else (place,) for place in places]
        return {axis: [point[index] for point in points] for index, axis in enumerate(axes)}
    point = places if isinstance(places, tuple) else (places,)
    return dict(zip(axes, point, strict=True))


def _members(
    label: str,
    size: int,
    *,
    space: BaseSpace | None = None,
    places: object = None,
    **values: object,
) -> ReserveElement:
    """Return members with a reserve and a trait of their own, zero by default, at places of a space if given."""
    own = {name: np.broadcast_to(np.asarray(value, dtype=float), size).copy() for name, value in values.items()}
    located = None if space is None or places is None else _places(space, places)
    return ReserveElement(label, **own, n_members=size, space=space, values=located)


def _resources(space: BaseSpace, places: object, resource: object) -> Element:
    """Return cells that hold a resource at places of a space, one cell for a single place."""
    size = len(places) if isinstance(places, list) else 1
    return Element('cells', values={'resource': resource, **_places(space, places)}, n_members=size, space=space)


def _feeding(uptake: float, gain: float, regrowth: float = 0.0) -> Interaction:
    """Return the uptake of the resource of a cell by the members in it, of which they gain a share.

    The resource of every cell grows back by `regrowth` each step.
    """

    def regrow(cell: CellView, system: SystemViewProtocol) -> None:
        cell.resource += regrowth

    def feed(forager: ForagerView, system: SystemViewProtocol) -> None:
        groups = set(system.get_groups('cells'))
        for cell in [other for other in forager.get_agents_here() if other.group in groups]:
            assert isinstance(cell, CellView)
            if forager.alive and cell.alive:
                taken = min(cell.resource, uptake)
                cell.resource -= taken
                forager.reserve += gain * taken

    return Interaction(
        'feeding',
        roles={'target': 'foragers', 'cells': 'cells'},
        laws=lambda s: [DynamicLaw(target=s.cells, update=regrow), DynamicLaw(target=s.target, update=feed)],
    )


def _upkeep(amount: float) -> Interaction:
    """Return the upkeep every forager pays from its reserve every step."""

    def pay(forager: ForagerView, system: SystemViewProtocol) -> None:
        forager.reserve -= amount

    return Interaction('upkeep', roles={'target': 'foragers'}, laws=lambda s: [DynamicLaw(target=s.target, update=pay)])


def _life(threshold: float = 0.0, probability: float = 0.0) -> BirthDeathInteraction:
    """Return the death of foragers below zero reserve and their split above a threshold with a probability."""
    return BirthDeathInteraction(
        'life',
        target='foragers',
        death=lambda forager, system: forager.reserve < 0,
        birth=lambda forager, system: probability if forager.reserve >= threshold else 0.0,
        split=('reserve',),
    )


def _forage(
    until: int,
    interactions: list,
    resource: float,
    reserve: float,
    size: int = 1,
) -> TrajectoryResult:
    """Return the trajectory of foragers in the one cell of a lattice that holds a resource."""
    space = LatticeSpace((1, 1))
    cells = _resources(space, (0, 0), resource)
    foragers = _members('foragers', size, space=space, places=(0, 0), reserve=reserve)
    system = System(elements=[cells, foragers], interactions=interactions, random_state=0)
    return system.prepare().simulate(until)


def _reserves(trajectory: TrajectoryResult, frame: int) -> list[float]:
    """Return the reserves of the foragers alive at a frame."""
    return trajectory.get_agents('foragers', frame).values['reserve'].tolist()


def test_live_forages_as_a_composition_of_transfers_and_a_life_cycle() -> None:
    """Test that a forager takes at most its uptake from its cell and gains it times the gain."""
    trajectory = _forage(2, [_feeding(uptake=2.0, gain=0.5), _life()], resource=3.0, reserve=0.0)
    assert trajectory.get_agents('cells', 2).values['resource'].tolist() == [0.0]
    assert _reserves(trajectory, 1) == [1.0]
    assert _reserves(trajectory, 2) == [1.5]


def test_live_shares_a_scarce_resource_between_foragers() -> None:
    """Test that two foragers of one cell take no more than the cell holds."""
    trajectory = _forage(1, [_feeding(uptake=1.0, gain=1.0)], resource=1.5, reserve=0.0, size=2)
    assert sorted(_reserves(trajectory, 1)) == [0.5, 1.0]


def test_live_removes_foragers_below_zero_reserve() -> None:
    """Test that a forager survives at zero reserve and dies when its upkeep takes its reserve below zero."""
    trajectory = _forage(2, [_upkeep(1.0), _life()], resource=0.0, reserve=1.0)
    assert _reserves(trajectory, 1) == [0.0]
    assert _reserves(trajectory, 2) == []


def test_live_member_schedule_runs_the_upkeep_and_the_death_of_each_forager_together() -> None:
    """Test that a forager pays its upkeep and dies below zero in its own activation, under the member schedule."""
    upkeep = _upkeep(1.0)
    life = BirthDeathInteraction(
        'life',
        target='foragers',
        death=lambda forager, system: forager.reserve < 0,
        schedule='member',
    )
    trajectory = _forage(2, [upkeep, life], resource=0.0, reserve=1.0, size=3)
    assert _reserves(trajectory, 1) == [0.0] * 3
    assert _reserves(trajectory, 2) == []


def test_live_splits_the_reserve_above_the_threshold() -> None:
    """Test that a forager at its threshold splits its reserve with an offspring, and one below it does not."""
    split = _forage(1, [_upkeep(1.0), _life(threshold=6.0, probability=1.0)], resource=0.0, reserve=8.0)
    kept = _forage(1, [_upkeep(1.0), _life(threshold=6.0, probability=1.0)], resource=0.0, reserve=6.0)
    assert _reserves(split, 1) == [3.5, 3.5]
    assert _reserves(kept, 1) == [5.0]


def test_live_feeds_foragers_on_the_nodes_of_a_network() -> None:
    """Test that foragers on a network take the resource of their own node."""
    space = NetworkSpace(nx.path_graph(2))
    cells = _resources(space, [0, 1], [1.0, 4.0])
    foragers = _members('foragers', 1, space=space, places=1)
    system = System(elements=[cells, foragers], interactions=[_feeding(uptake=10.0, gain=1.0)], random_state=0)
    trajectory = system.prepare().simulate(1)
    assert _reserves(trajectory, 1) == [4.0]
    assert trajectory.get_agents('cells', 1).values['resource'].tolist() == [1.0, 0.0]


def test_live_rate_draws_a_poisson_number_of_births() -> None:
    """Test that births at a rate follow a Poisson number of that mean, each with the offspring count."""
    parents = _members('parents', 400)
    births = BirthDeathInteraction('births', target='parents', rate=1.5, offspring=2)
    trajectory = System(elements=[parents], interactions=[births], random_state=0).prepare().simulate(1)
    assert np.allclose(len(trajectory.get_agents('parents', 1).values['reserve']) / 400 - 1, 3.0, rtol=0.1, atol=0)


def test_live_places_offspring_in_free_neighboring_cells() -> None:
    """Test that offspring placed in neighbouring cells take free cells only, and fewer are born when none is free."""
    parents = _members('parents', 1, space=LatticeSpace((3, 3), metric='chebyshev'), places=(1, 1))
    births = BirthDeathInteraction('births', target='parents', birth=1.0, offspring=12, placement='neighbor')
    trajectory = System(elements=[parents], interactions=[births]).prepare().simulate(1)
    locations = {tuple(cell) for cell in np.asarray(trajectory.get_agents('parents', 1).locations).tolist()}
    assert len(locations) == 9


def test_live_inherits_and_mutates_the_states_of_offspring() -> None:
    """Test that offspring copy the inherited states of their parent, changed by the mutation."""

    def mutate(values, system):
        """Raise the inherited trait by one."""
        return {**values, 'trait': values['trait'] + 1.0}

    parents = _members('parents', 1, trait=2.0, reserve=5.0)
    births = BirthDeathInteraction('births', target='parents', birth=1.0, inherit=('trait',), mutate=mutate)
    trajectory = System(elements=[parents], interactions=[births]).prepare().simulate(1)
    values = trajectory.get_agents('parents', 1).values
    assert values['trait'].tolist() == [2.0, 3.0]
    assert values['reserve'].tolist() == [5.0, 0.0]


def _cycle(life: BirthDeathInteraction, *groups: Element, until: int = 1) -> TrajectoryResult:
    """Return the trajectory of groups of reserve members on a lattice under a life cycle."""
    return System(elements=list(groups), interactions=[life], random_state=0).prepare().simulate(until)


def test_live_creates_offspring_in_another_group_with_given_values() -> None:
    """Test that births into another group create members of it with the values of the parent's function."""
    parents = _members('parents', 2, space=LATTICE, trait=[1.0, 2.0])
    young = _members('young', 1, space=LATTICE, places=(0, 0))
    life = BirthDeathInteraction(
        'life',
        target='parents',
        birth=1.0,
        group='young',
        values=lambda parent, system: {'trait': parent.trait * 10},
    )
    trajectory = _cycle(life, parents, young)
    assert sorted(trajectory.get_agents('young', 1).values['trait'].tolist()) == [0.0, 10.0, 20.0]
    assert len(trajectory.get_agents('parents', 1).values['trait']) == 2
    assert trajectory.get_values('life.births')[-1] == 2


def test_live_replaces_parents_by_their_offspring() -> None:
    """Test that with replacement a parent is removed after its births, also when it has no offspring."""
    parents = _members('parents', 4, space=LATTICE)
    life = BirthDeathInteraction(
        'life',
        target='parents',
        birth=1.0,
        offspring=lambda parent, system: 2 if parent.id % 2 else 0,
        values=lambda parent, system: {'trait': parent.trait + 1},
        replace=True,
    )
    values = _cycle(life, parents).get_agents('parents', 1).values
    assert values['trait'].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_live_keeps_a_share_of_the_split_states() -> None:
    """Test that a parent keeps the share `keep` of a split state and its offspring take the rest."""
    parents = _members('parents', 1, space=LATTICE, reserve=8.0)
    life = BirthDeathInteraction('life', target='parents', birth=1.0, offspring=2, split=('reserve',), keep=0.5)
    assert _reserves_of(_cycle(life, parents)) == [2.0, 2.0, 4.0]


def test_live_resets_a_parent_after_its_birth() -> None:
    """Test that a parent takes the reset values after it gives birth, and a parent that does not keeps its own."""
    parents = _members('parents', 2, space=LATTICE, reserve=[3.0, 1.0])
    life = BirthDeathInteraction(
        'life',
        target='parents',
        birth=lambda parent, system: parent.reserve >= 2,
        reset={'reserve': 0.0},
        values=lambda parent, system: {'reserve': 0.5},
    )
    assert _reserves_of(_cycle(life, parents)) == [0.0, 0.5, 1.0]


def test_live_renews_dying_agents_in_place() -> None:
    """Test that a renewed agent keeps its identity and the states the new values leave out."""
    parents = _members('parents', 2, space=LATTICE, reserve=[-1.0, 2.0], trait=[7.0, 8.0])
    life = BirthDeathInteraction(
        'life',
        target='parents',
        death=lambda agent, system: agent.reserve < 0,
        renew=True,
        values=lambda agent, system: {'reserve': 1.0},
    )
    trajectory = _cycle(life, parents)
    values = trajectory.get_agents('parents', 1).values
    assert values['reserve'].tolist() == [1.0, 2.0]
    assert values['trait'].tolist() == [7.0, 8.0]
    assert trajectory.get_values('life.deaths')[-1] == 1


def test_live_culls_kin_of_another_group() -> None:
    """Test that an agent removes the first member of the other group that is its kin."""
    owners = _members('owners', 2, space=LATTICE, trait=[0.0, 1.0])
    owned = _members('owned', 3, space=LATTICE, trait=[1.0, 0.0, 1.0])
    life = BirthDeathInteraction(
        'life',
        target='owners',
        group='owned',
        cull=lambda owner, system: owner.trait == 1.0,
        kin=lambda owner, member: member.trait == owner.trait,
    )
    assert _cycle(life, owners, owned).get_agents('owned', 1).values['trait'].tolist() == [0.0, 1.0]


def test_live_brings_arrivals_at_placed_locations() -> None:
    """Test that a Poisson number of arrivals join the group at the placement's locations with drawn values."""
    members = _members('members', 1, space=LATTICE, places=(2, 1))
    life = BirthDeathInteraction(
        'life',
        target='members',
        arrival=lambda system: 50.0,
        placement=lambda parent, system: (2, 1),
        values=lambda parent, system: {'trait': float(system.random_state.integers(5))},
    )
    trajectory = _cycle(life, members, until=4)
    snapshot = trajectory.get_agents('members', 4)
    assert np.allclose((len(snapshot.values['trait']) - 1) / 4, 50.0, rtol=0.2, atol=0)
    assert {tuple(cell) for cell in np.asarray(snapshot.locations).tolist()} == {(2, 1)}
    assert set(snapshot.values['trait'].tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0}


def _reserves_of(trajectory: TrajectoryResult) -> list[float]:
    """Return the sorted reserves of the parents at the first frame."""
    return sorted(trajectory.get_agents('parents', 1).values['reserve'].tolist())


def test_check_rejects_invalid_arguments_of_birth_death() -> None:
    """Test that invalid placements, births, and values are rejected.

    An unknown placement, two kinds of birth, and values that are not numbers or functions are rejected.
    """
    for arguments in [
        {'placement': 'far'},
        {'birth': 0.5, 'rate': 1.0},
        {'death': 'old'},
        {'mutate': 3},
        {'keep': 'half'},
        {'values': 1.0},
        {'cull': 'half'},
        {'pick': 'last'},
        {'schedule': 'parallel'},
        {'schedule': 'member', 'arrival': 1.0},
    ]:
        with expect_error(ValidationError):
            BirthDeathInteraction('life', target='foragers', **arguments).prepare()


def test_live_culls_a_random_member_of_its_group_after_a_replacement() -> None:
    """Test that a parent replaced by its offspring still removes a random member of its own group."""
    parents = _members('parents', 4, space=LATTICE, trait=1.0)
    life = BirthDeathInteraction(
        'life',
        target='parents',
        birth=1.0,
        offspring=2,
        inherit=('trait',),
        replace=True,
        cull=1.0,
        pick='random',
        schedule='member',
    )
    system = System(
        elements=[parents],
        interactions=[life],
        solver=MesaSolver(phases={'default': {'activation': 'visits', 'visits': 0.5}}),
        random_state=0,
    )
    trajectory = system.prepare().simulate(1)
    assert len(trajectory.get_agents('parents', 1).ids) == 4


def test_variant_refuses_an_unknown_value_and_lists_what_it_takes() -> None:
    """Test that a placement and a pick refuse a value that is no name, and list their names and functions."""
    for arguments, message in [
        ({'placement': object()}, 'Unknown placement .*a function'),
        ({'pick': object()}, "Unknown pick .*'first', 'random'"),
    ]:
        with expect_error(ValidationError, message):
            BirthDeathInteraction('a', target='b', **arguments).prepare()


def test_live_functions_read_the_parameters_of_the_interaction() -> None:
    """Test that a death function reads a parameter of the interaction, which `set_params` changes."""
    life = BirthDeathInteraction(
        'life',
        target='foragers',
        death=lambda forager, system: forager.reserve < system.get_parameter('floor'),
        params={'floor': 0.5},
    )
    space = LatticeSpace((1, 1))
    foragers = _members('foragers', 2, space=space, places=(0, 0), reserve=1.0)
    system = System(elements=[_resources(space, (0, 0), 0.0), foragers], interactions=[life], random_state=0)
    assert _reserves(system.prepare().simulate(1), 1) == [1.0, 1.0]
    assert _reserves(system.set_params(life__floor=2.0).prepare().simulate(1), 1) == []


test_live_forages_as_a_composition_of_transfers_and_a_life_cycle()
test_live_shares_a_scarce_resource_between_foragers()
test_live_removes_foragers_below_zero_reserve()
test_live_member_schedule_runs_the_upkeep_and_the_death_of_each_forager_together()
test_live_splits_the_reserve_above_the_threshold()
test_live_feeds_foragers_on_the_nodes_of_a_network()
test_live_rate_draws_a_poisson_number_of_births()
test_live_places_offspring_in_free_neighboring_cells()
test_live_inherits_and_mutates_the_states_of_offspring()
test_live_creates_offspring_in_another_group_with_given_values()
test_live_replaces_parents_by_their_offspring()
test_live_keeps_a_share_of_the_split_states()
test_live_resets_a_parent_after_its_birth()
test_live_renews_dying_agents_in_place()
test_live_culls_kin_of_another_group()
test_live_brings_arrivals_at_placed_locations()
test_check_rejects_invalid_arguments_of_birth_death()
test_live_culls_a_random_member_of_its_group_after_a_replacement()
test_variant_refuses_an_unknown_value_and_lists_what_it_takes()
test_live_functions_read_the_parameters_of_the_interaction()
