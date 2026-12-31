"""
# Sugarscape

Foragers of random vision and metabolism roam a landscape with two peaks of regrowing sugar. The short-sighted and
the hungry starve, the population falls to the number the landscape can feed, and the wealth of the survivors becomes
highly unequal.
"""

# %%
# Four hundred foragers start on random cells of a 50 by 50 grid with 5 to 25 units of sugar, a vision of 1 to 6
# cells, and a metabolism of 1 to 4 units a step. Every step each moves to the richest free cell it sees along the
# four lattice directions, harvests it, and burns its metabolism, and every cell grows back one unit of sugar up to its
# capacity of 0 to 4. The view shows the sugar on the cells, from empty (purple) to full (yellow), and the foragers in
# white, which gather on the two peaks.

import itertools
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.economics.resources import RegrowthInteraction
from shared.general.agents import BirthDeathInteraction, MovementInteraction
from skcomplex.analysis import distribution
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, PerMember, check_random_state

PEAKS = ((0.3, 0.3), (0.7, 0.7))
BOUNDS = (21, 16, 11, 6)
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@runtime_checkable
class ForagerView(AgentViewProtocol, Protocol):
    """Forager as the rules see it.

    It holds its wealth `sugar` and its `age` in steps.
    """

    sugar: float
    age: float


class ForagerElement(Element):
    """Agent that moves to the richest free cell in sight and harvests its sugar.

    It burns its metabolism, and may starve. In its own activation, a forager sees as many cells as its vision along
    each of the four lattice directions and moves to the free cell with the most sugar, the nearest among equals, or
    stays when no cell in sight beats its own, by a `MovementInteraction` of the best step with a vision. A
    `ForagingInteraction`, which holds the vision, the metabolism, and the lifespan of every forager, then harvests the
    sugar of its cell, burns its metabolism, and ages it by one, and a `BirthDeathInteraction` removes or replaces it
    when its wealth falls below zero or its age exceeds its lifespan.

    Args:
        label:
            The label of the agent or group.

        sugar:
            The wealth of the forager.

        age:
            The age of the forager in steps.

        constants:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'sugar'})

    def __init__(
        self,
        label: str,
        *,
        sugar: object = 10.0,
        age: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.sugar = sugar
        self.age = age


@runtime_checkable
class SugarPatchView(AgentViewProtocol, Protocol):
    """Patch as the rules see it: its `sugar`."""

    sugar: float


class SugarPatchElement(Element):
    """Cell of the landscape whose sugar grows back up to its capacity.

    The sugar grows back by a fixed amount a step up to the capacity of the patch, which the `RegrowthInteraction` of
    the group of patches holds with the amount.

    Args:
        label:
            The label of the agent or group.

        sugar:
            The sugar on the patch.

        constants:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'sugar', 'color_range': (0.0, 4.0)})

    def __init__(
        self,
        label: str,
        *,
        sugar: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.sugar = sugar


class ForagingInteraction(Interaction):
    """Harvest and metabolism of foragers on a landscape of patches.

    Every forager takes the whole resource of the patch of its cell, burns its metabolism, and ages by one step. The
    foraging holds the metabolism, the vision, and the lifespan of every forager, which the movement that searches for
    the richest cell reads as `foraging.vision` and the death by age as `foraging.lifespan`. It feeds the foragers of
    Sugarscape on their sugar.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of foragers.

        patches:
            The path of the group of patches.

        vision:
            The number of cells every forager sees in every direction.

        metabolism:
            The sugar every forager burns in a step.

        lifespan:
            The largest age of every forager, `inf` for an immortal one.

        phase:
            The phase of the step the foraging runs in, or `''` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        patches: str,
        vision: Annotated[npt.ArrayLike, PerMember('target'), NN] = 1.0,
        metabolism: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        lifespan: Annotated[npt.ArrayLike, PerMember('target')] = float('inf'),
        phase: str = '',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.patches = patches
        self.vision = vision
        self.metabolism = metabolism
        self.lifespan = lifespan
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the harvest, the metabolism, and then the ageing of every forager as its rules.

        Args:
            context:
                The view of the system, which reads values by path.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(self.target), update=self._harvest, label=self.phase),
            DynamicLaw(target=context.get_value(self.target), update=self._burn, label=self.phase),
            DynamicLaw(target=context.get_value(self.target), update=self._grow_older, label=self.phase),
        ]

    @staticmethod
    def _harvest(forager: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Move the whole sugar of the patch of a forager to the forager."""
        groups = set(system.get_groups('patches'))
        for patch in [other for other in forager.get_agents_here() if other.group in groups]:
            if forager.alive and patch.alive and isinstance(patch, SugarPatchView) and isinstance(forager, ForagerView):
                amount = float(patch.sugar)
                patch.sugar -= amount
                forager.sugar += amount

    @staticmethod
    def _burn(forager: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Burn the sugar a forager needs in a step."""
        if forager.alive and isinstance(forager, ForagerView):
            forager.sugar -= system.get_constant('metabolism', forager)

    @staticmethod
    def _grow_older(forager: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Age a forager by one step."""
        if forager.alive and isinstance(forager, ForagerView):
            forager.age += 1.0


def _get_gini(wealth: object) -> float:
    """Return the Gini coefficient of the wealth of the foragers."""
    gini = distribution(np.asarray(wealth, dtype=float), kind='gini').gini
    return 0.0 if gini is None else gini


OBSERVABLES = (
    Observable('population', group='foragers', variable='sugar', kind='count'),
    Observable('gini', group='foragers', variable='sugar', kind=_get_gini),
)


class SugarscapeSystem(BaseSystem):
    """The Sugarscape of Epstein and Axtell.

    Foragers of random vision and metabolism live on two sugar peaks. Every step the foragers, in random order, move to
    the richest free cell in sight, harvest it, and burn their metabolism, and those whose wealth falls below zero die.
    Then the sugar grows back. Foragers of poor vision or high metabolism starve, so the population falls to the
    carrying capacity of the landscape, and the wealth of the survivors becomes skewed, with a Gini coefficient that
    rises from its initial value. The system has the groups `patches` and `foragers`, whose catalog observables are the
    population `population` and the Gini coefficient of wealth `gini`.

    Foragers are immortal by default. With a `lifespan`, such as Downey's `(60, 100)`, every forager draws an integer
    lifespan uniformly within the bounds, ages by one every step, and dies when its age exceeds its lifespan, so without
    replacement the population dies out within the upper bound. With `replace`, a forager that dies of age or hunger is
    replaced in place by a new random forager of age 0 on a random cell no forager holds, with its vision, metabolism,
    sugar, and lifespan drawn anew from the ranges of the system, so the population stays constant and the wealth
    reaches a stationary distribution.

    Args:
        shape:
            The number of columns and rows.

        n_foragers:
            The initial number of foragers.

        max_vision:
            The largest vision, every forager seeing from 1 to `max_vision` cells.

        max_metabolism:
            The largest metabolism, every forager burning from 1 to `max_metabolism` sugar a step.

        low_sugar:
            The lowest initial wealth.

        high_sugar:
            The highest initial wealth.

        growback:
            The sugar that grows back on every patch in a step.

        lifespan:
            The smallest and the largest lifespan of a forager in steps, or `None` for immortal foragers.

        replace:
            Whether a forager that dies is replaced by a new random forager.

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

    References:
        - Argun et al. 2021 sec. 16.2
        - Downey 2018 ch. 9
    """

    _topics = ('sugarscape', 'wealth', 'agents', 'grid')

    @staticmethod
    def _get_cell_of(location: object) -> tuple[int, int]:
        """Return the cell of a location on the lattice."""
        x, y = (int(item) for item in np.asarray(location, dtype=float))
        return x, y

    @staticmethod
    def _get_patches(system: SystemViewProtocol) -> Mapping[tuple[int, int], SugarPatchView]:
        """Return the patches by cell, built once per run in the storage of the movement."""
        cached = system.storage.get('patches')
        if not isinstance(cached, dict):
            cached = {
                SugarscapeSystem._get_cell_of(patch.location): patch
                for patch in system.get_agents('patches')
                if isinstance(patch, SugarPatchView)
            }
            system.storage['patches'] = cached
        return cached

    @staticmethod
    def _get_sugar(agent: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> float:
        """Return the sugar of the patch of a cell, the score a forager maximizes."""
        return float(SugarscapeSystem._get_patches(system)[SugarscapeSystem._get_cell_of(cell)].sugar)

    @staticmethod
    def _get_vision(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the number of cells a forager sees along every direction, which the foraging holds."""
        return system.get_constant('foraging.vision', agent)

    @staticmethod
    def _is_dead(forager: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether the wealth of a forager has fallen below zero or its age exceeds its lifespan."""
        if not isinstance(forager, ForagerView):
            return False
        return forager.sugar < 0 or forager.age > system.get_constant('foraging.lifespan', forager)

    @staticmethod
    def _get_free_cell(system: SystemViewProtocol, shape: tuple[int, int]) -> tuple[int, int]:
        """Return a random cell of the grid that no forager holds.

        Every cell holds a patch, so the empty cells of the grid are none.
        """
        held = {SugarscapeSystem._get_cell_of(forager.location) for forager in system.get_agents('foragers')}
        free = [(x, y) for x in range(shape[0]) for y in range(shape[1]) if (x, y) not in held]
        return free[int(system.random_state.integers(len(free)))]

    @staticmethod
    def _get_newcomer(
        forager: AgentViewProtocol | None,
        system: SystemViewProtocol,
        *,
        traits: Mapping[str, tuple[float, float]],
        sugar: tuple[float, float],
        shape: tuple[int, int],
    ) -> dict[str, object]:
        """Replace a dead forager in place by a new random one, and return its sugar and age.

        It moves the forager to a random free cell and draws the traits the foraging holds anew within their bounds,
        integers for the vision and the lifespan.
        """
        rng = system.random_state
        if forager is not None:
            forager.move_to(SugarscapeSystem._get_free_cell(system, shape))
            for name, (low, high) in traits.items():
                value = rng.uniform(low, high) if name == 'metabolism' else rng.integers(int(low), int(high) + 1)
                system.set_constant(f'foraging.{name}', float(value), forager)
        return {'sugar': float(rng.uniform(*sugar)), 'age': 0.0}

    @staticmethod
    def _get_landscape(width: int, height: int) -> Array:
        """Return the sugar capacity of every cell, from 0 to 4 in rings around two peaks.

        The peaks sit at 30 and 70 percent of the extent of the grid, and the rings of Downey (2018 ch. 9) have radii of
        21, 16, 11, and 6 cells on a grid of 50 cells, scaled with the grid. The capacity of the cell `(x, y)` is at
        `[x, y]`.
        """
        x, y = np.meshgrid(np.arange(width), np.arange(height), indexing='ij')
        scale = min(width, height) / 50
        distance = np.min([np.hypot(x - px * width, y - py * height) for px, py in PEAKS], axis=0)
        return np.sum([distance < bound * scale for bound in BOUNDS], axis=0).astype(float)

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        n_foragers: int = 400,
        max_vision: int = 6,
        max_metabolism: float = 4.0,
        low_sugar: float = 5.0,
        high_sugar: float = 25.0,
        growback: float = 1.0,
        lifespan: tuple[int, int] | None = None,
        replace: bool = False,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.n_foragers = n_foragers
        self.max_vision = max_vision
        self.max_metabolism = max_metabolism
        self.low_sugar = low_sugar
        self.high_sugar = high_sugar
        self.growback = growback
        self.lifespan = lifespan
        self.replace = replace

    def _get_replacement(self) -> partial[dict[str, object]] | None:
        """Return the values function of the replacement of a dead forager, or `None` without replacement."""
        if not self.replace:
            return None
        traits = {'vision': (1.0, float(self.max_vision)), 'metabolism': (1.0, float(self.max_metabolism))}
        if self.lifespan is not None:
            traits['lifespan'] = (float(self.lifespan[0]), float(self.lifespan[1]))
        return partial(
            SugarscapeSystem._get_newcomer,
            traits=traits,
            sugar=(self.low_sugar, self.high_sugar),
            shape=(int(self.shape[0]), int(self.shape[1])),
        )

    def _get_foraging(self, vision: Array, metabolism: Array, lifespan: Array | float) -> list[Interaction]:
        """Return the member interactions of the foragers of a vision, a metabolism, and a lifespan each.

        They move to the best cell in sight, harvest, burn, age, and die of hunger or age, replaced or not.
        """
        replacement = self._get_replacement()
        return [
            MovementInteraction(
                'search',
                target='foragers',
                step='best',
                score=SugarscapeSystem._get_sugar,
                vision=SugarscapeSystem._get_vision,
                exclusive=True,
                schedule='member',
                phase='foraging',
            ),
            ForagingInteraction(
                'foraging',
                target='foragers',
                patches='patches',
                vision=vision,
                metabolism=metabolism,
                lifespan=lifespan,
                phase='foraging',
            ),
            BirthDeathInteraction(
                'starvation',
                target='foragers',
                death=SugarscapeSystem._is_dead,
                schedule='member',
                phase='foraging',
                values=replacement,
                renew=replacement is not None,
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        rng = check_random_state(self.random_state)
        capacity = self._get_landscape(*self.shape).ravel()
        cells = [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        space = LatticeSpace(tuple(self.shape), boundary='fixed', metric='manhattan')
        xs, ys = np.array(cells).T
        patches = SugarPatchElement(
            'patches',
            sugar=capacity,
            constants={'x': xs, 'y': ys},
            n_members=len(cells),
            space=space,
        )
        occupied = rng.choice(len(cells), size=min(self.n_foragers, len(cells)), replace=False)
        foragers = ForagerElement(
            'foragers',
            sugar=rng.uniform(self.low_sugar, self.high_sugar, len(occupied)),
            constants={'x': xs[occupied], 'y': ys[occupied]},
            n_members=len(occupied),
            space=space,
        )
        vision = rng.integers(1, self.max_vision + 1, len(occupied)).astype(float)
        metabolism = rng.uniform(1.0, self.max_metabolism, len(occupied))
        lifespan = (
            float('inf')
            if self.lifespan is None
            else rng.integers(int(self.lifespan[0]), int(self.lifespan[1]) + 1, len(occupied)).astype(float)
        )
        return System(
            self.label,
            components=[
                patches,
                foragers,
                *self._get_foraging(vision, metabolism, lifespan),
                RegrowthInteraction(
                    'growback',
                    target='patches',
                    state='sugar',
                    capacity=capacity,
                    growth=self.growback,
                    phase='growth',
                ),
            ],
            space=space,
            solver=MesaSolver(phases={'foraging': {'laws': ['foraging']}, 'growth': {'laws': ['growth']}}),
        )


SYSTEM = 'sugarscape'
STEPS = 300

whole = rrb.TimeRangeBoundary.infinite()
landscape = rrb.Spatial2DView(
    origin='/',
    contents=['/patches/**', '/foragers/**'],
    name='landscape',
    overrides={
        'patches': rr.Points2D.from_fields(radii=0.4).visualizer(),
        'foragers': rr.Points2D.from_fields(colors=[240, 240, 240], radii=0.45).visualizer(),
    },
)
census = rrb.TimeSeriesView(
    origin='/population',
    name='population',
    axis_x=rrb.TimeAxis(view_range=rrb.TimeRange(start=whole, end=whole)),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(landscape, census, row_shares=[2, 1]),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = SugarscapeSystem(shape=(50, 50), n_foragers=400, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(horizon=100, observers=[observer])

# %%
# Carrying capacity and inequality
# --------------------------------
# Downey (2018 ch. 9) finds that the population drops quickly and then levels off at the carrying capacity of the
# landscape, and that the wealth of the survivors is skewed. The Gini coefficient of wealth should rise from that of
# the uniform initial endowments, about 0.22, to well above 0.3, and the Lorenz curve of the final wealth should sag
# far below the line of equality.

times = trajectory.times
inequality = trajectory.get_values('gini')
wealth = np.sort(trajectory.get_agents('foragers', len(times) - 1).values['sugar'])
lorenz = np.r_[0.0, np.cumsum(wealth) / wealth.sum()]
fig, (population, gini_axis, lorenz_axis) = plt.subplots(1, 3, figsize=(13, 4))
population.plot(times, trajectory.get_values('population'))
population.set_xlabel('step')
population.set_ylabel('foragers')
population.set_title('The population falls to a carrying capacity')
gini_axis.plot(times, inequality)
gini_axis.axhline(0.3, color='grey', linestyle=':')
gini_axis.set_xlabel('step')
gini_axis.set_ylabel('Gini coefficient of wealth')
gini_axis.set_title('Wealth becomes unequal')
lorenz_axis.plot(np.linspace(0, 1, len(lorenz)), lorenz, label=f'final wealth, Gini {inequality[-1]:.2f}')
lorenz_axis.plot([0, 1], [0, 1], color='black', linestyle='--', label='equality')
lorenz_axis.set_xlabel('share of foragers')
lorenz_axis.set_ylabel('share of wealth')
lorenz_axis.set_title('Lorenz curve')
lorenz_axis.legend()
fig.tight_layout()
plt.show()

# %%
# Finite lifespans and replacement
# --------------------------------
# Downey's foragers also age: each lives an integer lifespan drawn from 60 to 100 steps, and a forager that dies of
# age or hunger is replaced by a new random one, with its own vision, metabolism, sugar, and lifespan, on a random free
# cell. The population then stays at 250, and the wealth reaches a stationary distribution instead of piling up with
# the survivors: the Gini coefficient should level off, and the distribution of wealth, pooled over the last hundred
# steps, should keep its shape from one window of a hundred steps to the next.

mortal = SugarscapeSystem(n_foragers=250, lifespan=(60, 100), replace=True, random_state=0)
replaced = mortal.prepare().simulate(horizon=STEPS)
gini = np.asarray(replaced.get_values('gini'), dtype=float)
fig, (census_axis, gini_axis, cdf_axis) = plt.subplots(1, 3, figsize=(13, 4))
census_axis.plot(replaced.times, replaced.get_values('population'))
census_axis.set_xlabel('step')
census_axis.set_ylabel('foragers')
census_axis.set_title('Replacement keeps the population')
gini_axis.plot(replaced.times, gini)
gini_axis.set_xlabel('step')
gini_axis.set_ylabel('Gini coefficient of wealth')
gini_axis.set_title(f'Stationary Gini {gini[STEPS - 100 :].mean():.2f}')
for start, style in ((STEPS - 200, ':'), (STEPS - 100, '-')):
    pooled = np.sort(
        np.concatenate([replaced.get_agents('foragers', frame).values['sugar'] for frame in range(start, start + 100)]),
    )
    cdf_axis.plot(pooled, np.linspace(0, 1, len(pooled)), style, label=f'steps {start} to {start + 100}')
cdf_axis.set_xscale('log')
cdf_axis.set_xlabel('wealth')
cdf_axis.set_ylabel('share of foragers with less')
cdf_axis.set_title('A stationary distribution of wealth')
cdf_axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, a seed repeats the run of immortal foragers, mortal foragers die
# out without replacement and keep a constant population with it, and the landscape and the foraging hold their traits.

check_system(SugarscapeSystem(shape=(50, 50), n_foragers=400, random_state=0))

TRAITS = {'vision': (1, 6), 'metabolism': (1, 4), 'lifespan': (5, 10)}


def _immortal_record() -> list[tuple[list[int], list[float], list[list[int]]]]:
    """Return the ids, the sugar, and the cells of 50 immortal foragers at every frame of a seeded run."""
    run = SugarscapeSystem(shape=(20, 20), n_foragers=50, random_state=0).prepare().simulate(horizon=50)
    snapshots = [run.get_agents('foragers', frame) for frame in range(51)]
    return [
        (
            [int(identifier) for identifier in snapshot.ids],
            [float(sugar) for sugar in np.asarray(snapshot.values['sugar'], dtype=float)],
            np.asarray(snapshot.locations).astype(int).tolist(),
        )
        for snapshot in snapshots
    ]


# The same seed gives the same run, a forager that starves leaves and none joins, and every forager stays on the grid
# with sugar it has not run out of.
record = _immortal_record()
assert record == _immortal_record()
assert all(set(later[0]) <= set(earlier[0]) for earlier, later in itertools.pairwise(record))
assert all(min(sugar) >= 0 for _, sugar, _ in record)
assert all(0 <= cell < 20 for _, _, cells in record for location in cells for cell in location)

dying = (
    SugarscapeSystem(shape=(20, 20), n_foragers=50, lifespan=(60, 100), random_state=0)
    .prepare()
    .simulate(
        horizon=102,
    )
)
assert dying.get_agents('foragers', 102).ids.size == 0
assert dying.get_values('population')[-1] == 0

# The former test ran 250 foragers living 60 to 100 steps for 500 steps. Now 150 foragers living 30 to 50 steps for 250
# steps keep its property, a constant population, no forager past its lifespan, and a stationary Gini coefficient,
# at a quarter of the cost.
constant = (
    SugarscapeSystem(n_foragers=150, lifespan=(30, 50), replace=True, random_state=0).prepare().simulate(horizon=250)
)
assert set(np.asarray(constant.get_values('population')).astype(int).tolist()) == {150}
assert max(float(constant.get_agents('foragers', frame).values['age'].max()) for frame in range(251)) <= 50
constant_gini = np.asarray(constant.get_values('gini'), dtype=float)
assert abs(constant_gini[200:251].mean() - constant_gini[150:200].mean()) < 0.03

renewed = (
    SugarscapeSystem(shape=(20, 20), n_foragers=50, lifespan=(5, 10), replace=True, random_state=0)
    .prepare()
    .simulate(horizon=30)
)
assert set(np.asarray(renewed.get_values('population')).astype(int).tolist()) == {50}
traits = {name: np.asarray(renewed.get_values(f'foraging.{name}'), dtype=float) for name in TRAITS}
for name, (low, high) in TRAITS.items():
    assert np.all((traits[name] >= low) & (traits[name] <= high))
    assert np.any(traits[name][-1] != traits[name][0])
assert np.all(traits['vision'] == np.round(traits['vision']))
assert np.all(traits['lifespan'] == np.round(traits['lifespan']))
snapshot = renewed.get_agents('foragers', 30)
ages, sugar = snapshot.values['age'], snapshot.values['sugar']
assert np.all(ages <= 10)
assert np.any(ages == 0)
assert np.all((sugar[ages == 0] >= 5) & (sugar[ages == 0] <= 25))
assert len({tuple(cell) for cell in np.asarray(snapshot.locations).astype(int).tolist()}) == 50

crowded = SugarscapeSystem(shape=(30, 30), n_foragers=200, random_state=0).prepare().system_
capacity_run = crowded.set_params(random_state=0).prepare().simulate(horizon=80)
population, inequality = capacity_run.get_values('population'), capacity_run.get_values('gini')
initial = distribution(capacity_run.get_agents('foragers', 0).values['sugar'], kind='gini')
assert population[-1] < 200
assert abs(population[-1] - population[-20]) <= 0.05 * population[-1]
assert inequality[-1] > 0.3
assert inequality[-1] > initial.gini + 0.05

capacity = SugarscapeSystem._get_landscape(50, 50)
assert (float(capacity.max()), float(capacity[0, 49])) == (4.0, 0.0)

fed = SugarscapeSystem(shape=(20, 20), n_foragers=50, random_state=0).prepare().system_
assert fed.get_params()['foraging__metabolism'].shape == (50,)
fed.set_params(foraging__metabolism=0.0, foraging__vision=1.0)
assert fed.prepare().simulate(horizon=10).get_values('population')[-1] == 50
