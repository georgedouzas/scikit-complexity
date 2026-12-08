"""Markets systems: Epstein and Axtell's Sugarscape.

Foragers live on a landscape of regrowing sugar.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.analysis import distribution
from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ...general.agents import BirthDeathInteraction, MovementInteraction
from ..common.resources import RegrowthInteraction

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

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.

    Examples:
        >>> from skcomplex.systems.economics.markets import ForagerElement
        >>> ForagerElement('foragers', sugar=5.0, n_members=3).n_members
        3
    """

    _visual = ('agents', {'color_by': 'sugar'})

    def __init__(
        self,
        label: str,
        *,
        sugar: object = 10.0,
        age: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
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

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.

    Examples:
        >>> from skcomplex.systems.economics.markets import SugarPatchElement
        >>> SugarPatchElement('patches', sugar=2.0, n_members=4).n_members
        4
    """

    _visual = ('agents', {'color_by': 'sugar', 'color_range': (0.0, 4.0)})

    def __init__(
        self,
        label: str,
        *,
        sugar: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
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
            The phase of the step the foraging runs in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.economics.markets import ForagingInteraction
        >>> ForagingInteraction('foraging', target='foragers', patches='patches', vision=[1.0, 3.0]).vision
        [1.0, 3.0]
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        patches: Role,
        vision: Annotated[npt.ArrayLike, PerMember('target'), NN] = 1.0,
        metabolism: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        lifespan: Annotated[npt.ArrayLike, PerMember('target')] = float('inf'),
        phase: str | None = None,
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
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context.target, self._harvest, phase=self.phase),
            UpdateLaw(context.target, self._burn, phase=self.phase),
            UpdateLaw(context.target, self._grow_older, phase=self.phase),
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
            forager.sugar -= system.get_parameter('metabolism', forager)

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

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.economics.markets import SugarscapeSystem
        >>> system = SugarscapeSystem(shape=(10, 10), n_foragers=20).prepare().system_
        >>> [group.n_members for group in system.elements]
        [100, 20]

        Downey's foragers live from 60 to 100 steps and are replaced when they die, so the population stays constant:

        >>> mortal = SugarscapeSystem(shape=(10, 10), n_foragers=20, lifespan=(60, 100), replace=True, random_state=0)
        >>> {int(size) for size in mortal.prepare().simulate(horizon=20).get_values('population')}
        {20}
    """

    _horizon = 100.0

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
        return system.get_parameter('foraging.vision', agent)

    @staticmethod
    def _is_dead(forager: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether the wealth of a forager has fallen below zero or its age exceeds its lifespan."""
        if not isinstance(forager, ForagerView):
            return False
        return forager.sugar < 0 or forager.age > system.get_parameter('foraging.lifespan', forager)

    @staticmethod
    def _get_free_cell(system: SystemViewProtocol, shape: tuple[int, int]) -> tuple[int, int]:
        """Return a random cell of the grid that no forager holds.

        Every cell holds a patch, so the empty cells of the grid are none.
        """
        held = {SugarscapeSystem._get_cell_of(forager.location) for forager in system.get_agents('target')}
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
                system.set_parameter(f'foraging.{name}', float(value), forager)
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
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        capacity = self._get_landscape(*self.shape).ravel()
        cells = [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        space = LatticeSpace(tuple(self.shape), boundary='fixed', metric='manhattan')
        xs, ys = np.array(cells).T
        patches = SugarPatchElement(
            'patches',
            sugar=capacity,
            values={'x': xs, 'y': ys},
            n_members=len(cells),
            space=space,
        )
        occupied = rng.choice(len(cells), size=min(self.n_foragers, len(cells)), replace=False)
        foragers = ForagerElement(
            'foragers',
            sugar=rng.uniform(self.low_sugar, self.high_sugar, len(occupied)),
            values={'x': xs[occupied], 'y': ys[occupied]},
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
            elements=[patches, foragers],
            interactions=[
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
            solver=MesaSolver(phases={'foraging': {}, 'growth': {}}),
        )
