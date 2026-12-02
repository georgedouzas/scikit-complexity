"""Active walkers that form trails by changing the ground they walk on."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw, UpdateLaw
from ....core.components.laws.utils import laplacian
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, check_random_state
from ...general.agents import BirthDeathInteraction, MovementInteraction

TRAIL = 'land/ground.V'


class GroundElement(Element):
    """Ground whose structure `G` is raised by footprints and recovers.

    A trail potential `V` smooths the structure.

    The structure relaxes back to bare ground as `G' = -G / T`, and walkers add footprints. The trail potential
    follows `V' = D ΔV + (G - V) / tau`, so it settles to the structure smoothed over a length `sqrt(D tau)`, the
    distance from which walkers notice a trail. The element holds the states and their parameters, and the system adds
    the fading, the diffusion, and the relaxation as interactions.

    Args:
        label:
            The label of the ground or the lattice field.

        G:
            The initial ground structure.

        V:
            The initial trail potential.

        space:
            The lattice whose cells hold the ground, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import GroundElement
        >>> GroundElement('ground').G
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        G: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        V: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.G = G
        self.V = V


@runtime_checkable
class WalkerView(AgentViewProtocol, Protocol):
    """View of a walker, with its states and parameters as attributes.

    The rules of `WalkerElement` read them with checked types.
    """

    goal_x: float
    goal_y: float
    arrived: float
    directedness: float
    attraction: float
    intensity: float
    G_max: float
    width: float
    height: float


class WalkerElement(Element):
    """Pedestrian who walks toward a goal, drawn to existing trails.

    The walker leaves footprints that build the trails.

    The walker heads along the unit vector toward its goal plus `attraction` times the gradient of the trail potential
    `V`, after Helbing, Keltsch, and Molnár. Every step it moves to a neighbouring cell with a probability that grows
    with `exp(directedness * cos angle)`, where the angle is between the step and the heading, and adds the footprint
    `intensity (1 - G / G_max)` to the ground. The step after it arrives at its goal it leaves the green, and a new
    walker enters there with another entry point as goal, drawn at random, a renewal in place. The system adds the
    step, the footprint, the renewal, and the arrival as member interactions.

    Args:
        label:
            The label of the agent or group.

        goal_x:
            The column of the goal.

        goal_y:
            The row of the goal.

        arrived:
            Whether the walker stood at its goal at the end of the previous step, 1 or 0.

        directedness:
            How strongly the walker heads for its goal.

        attraction:
            How strongly trails draw the walker.

        intensity:
            The footprint on bare ground.

        G_max:
            The largest ground structure.

        width:
            The number of columns of the grid.

        height:
            The number of rows of the grid.

        values:
            Further values by name, such as the cells `x` and `y` of the walkers, or `None`.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The grid the walkers walk on, whose axes `x` and `y` place them, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import WalkerElement
        >>> WalkerElement('walkers', n_members=4).n_members
        4
    """

    _visual = ('agents', {'color_by': 'goal_x'})

    def __init__(
        self,
        label: str,
        *,
        goal_x: float | Array = 0.0,
        goal_y: float | Array = 0.0,
        arrived: Annotated[float | Array, FiniteEnumeratedSet([0, 1])] = 0.0,
        directedness: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        attraction: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        intensity: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        G_max: Annotated[float, RealSet.open(0, oo)] = 5.0,
        width: Annotated[float, RealSet.open(0, oo)] = 30.0,
        height: Annotated[float, RealSet.open(0, oo)] = 30.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.arrived = arrived
        self.directedness = directedness
        self.attraction = attraction
        self.intensity = intensity
        self.G_max = G_max
        self.width = width
        self.height = height


class ActiveWalkersSystem(BaseSystem):
    """Active walkers who wear a system of trails into a green.

    They walk between the corners of the green.

    Walkers prefer existing trails to the direct way, and trails fade unless they are used, so a few shared trails
    emerge that bundle the ways between the corners, a compromise between short and comfortable routes. The system has
    the walkers `people/walkers`, the ground structure `land/ground.G`, and the trail potential `land/ground.V`.

    Args:
        shape:
            The number of rows and columns of the green.

        n_walkers:
            The number of walkers.

        attraction:
            How strongly trails draw the walkers.

        T:
            The durability of trails.

        D:
            The diffusion of the trail potential.

        tau:
            The relaxation time of the trail potential.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the starting corners and goals.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Helbing, Keltsch, and Molnár 1997
        - arXiv:cond-mat/0012229

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import ActiveWalkersSystem
        >>> [child.label for child in ActiveWalkersSystem(random_state=0).prepare().system_.systems]
        ['people', 'land']
    """

    _topics = ('agents', 'field', 'trail formation', 'co-simulation')

    def __init__(
        self,
        *,
        shape: int = 30,
        n_walkers: int = 20,
        attraction: float = 1.0,
        T: float = 200.0,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 300,
        dt: float | None = 1,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.n_walkers = n_walkers
        self.attraction = attraction
        self.T = T
        self.D = D
        self.tau = tau

    @staticmethod
    def _get_corners(width: int, height: int) -> list[tuple[int, int]]:
        """Return the four corner cells of a grid, the entry points of the walkers."""
        return [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]

    @staticmethod
    def _get_durability(namespace: SimpleNamespace) -> Expression:
        """Return the durability `T` of trails.

        It is the time over which the structure fades to bare ground.
        """
        durability: Expression = namespace.T
        return durability

    @staticmethod
    def _get_diffusion(namespace: SimpleNamespace) -> Expression:
        """Return the diffusion coefficient `D` of the trail potential."""
        coefficient: Expression = namespace.D
        return coefficient

    @staticmethod
    def _get_structure(namespace: SimpleNamespace) -> Expression:
        """Return the ground structure `G`, the goal of the trail potential."""
        structure: Expression = namespace.target.G
        return structure

    @staticmethod
    def _get_relaxation(namespace: SimpleNamespace) -> Expression:
        """Return the relaxation time `tau` of the trail potential."""
        time: Expression = namespace.tau
        return time

    def _get_goal(self, walker: AgentViewProtocol | None, system: SystemViewProtocol) -> dict[str, object]:
        """Return a random entry point other than the cell of a walker as its goal."""
        if not isinstance(walker, WalkerView):
            return {}
        here = cast('tuple[int, int]', walker.location)
        goals = [corner for corner in self._get_corners(round(walker.width), round(walker.height)) if corner != here]
        goal_x, goal_y = goals[int(system.random_state.integers(len(goals)))]
        return {'goal_x': float(goal_x), 'goal_y': float(goal_y)}

    @staticmethod
    def _has_arrived(walker: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether a walker stands at its goal."""
        del system
        return isinstance(walker, WalkerView) and walker.location == (round(walker.goal_x), round(walker.goal_y))

    def _waits(self, walker: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether a walker arrived at its goal in the previous step.

        Such a walker leaves the green now.
        """
        return self._has_arrived(walker, system) and isinstance(walker, WalkerView) and bool(walker.arrived)

    def _walks(self, walker: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether a walker is away from its goal.

        Such a walker steps.
        """
        return not self._has_arrived(walker, system)

    def _get_arrived(self, walker: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return whether a walker stands at its goal at the end of its activation."""
        return float(self._has_arrived(walker, system))

    def _arrive(self, walker: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Mark whether a walker stands at its goal at the end of its activation."""
        if isinstance(walker, WalkerView):
            walker.arrived = self._get_arrived(walker, system)

    @staticmethod
    def _get_step(walker: AgentViewProtocol, system: SystemViewProtocol) -> object:
        """Return a neighbouring cell drawn with a weight growing with its alignment.

        The alignment is that of the step with the heading.

        The heading is the unit vector toward the goal plus `attraction` times the gradient of the trail potential, and
        the weight of a step is `exp(directedness * cos angle)`, where the angle is between the step and the heading.
        """
        if not isinstance(walker, WalkerView):
            return None
        x, y = cast('tuple[int, int]', walker.location)
        cells = cast('list[tuple[int, int]]', list(walker.get_neighbor_cells()))
        goal = np.array([walker.goal_x - x, walker.goal_y - y])
        steps = np.array([(cell[0] - x, cell[1] - y) for cell in cells], dtype=float)
        lengths = np.hypot(steps[:, 0], steps[:, 1])
        rises = np.array([system.get_field(TRAIL, cell) for cell in cells]) - system.get_field(TRAIL, (x, y))
        slope = 2 * (steps / lengths[:, None] ** 2).T @ rises / len(cells)
        heading = goal / max(float(np.hypot(*goal)), 1e-12) + walker.attraction * slope
        alignment = steps @ heading / (lengths * max(float(np.hypot(*heading)), 1e-12))
        weights = np.exp(walker.directedness * (alignment - alignment.max()))
        return cells[int(system.random_state.choice(len(cells), p=weights / weights.sum()))]

    @staticmethod
    def _has_stepped(walker: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> bool:
        """Return whether a walker stepped in its activation.

        It steps since it had not arrived at its goal before.
        """
        del cell, system
        return isinstance(walker, WalkerView) and not walker.arrived

    @staticmethod
    def _get_footprint(walker: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> float:
        """Return the footprint a walker leaves on the ground of its cell.

        The footprint is `intensity (1 - G / G_max)`.
        """
        if not isinstance(walker, WalkerView):
            return 0.0
        return walker.intensity * (1 - system.get_field('ground.G', cell) / walker.G_max)

    def _deposit_footprint(self, walker: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Leave the footprint of a walker that stepped on the ground of its cell."""
        cell = walker.location_key
        if not walker.alive or not self._has_stepped(walker, cell, system):
            return
        system.deposit('ground.G', cell, self._get_footprint(walker, cell, system))

    def _prepare(self, context: None = None) -> None:
        """Set active walkers who wear a system of trails into a green.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        corners = self._get_corners(self.shape, self.shape)
        starts = rng.integers(len(corners), size=self.n_walkers)
        goals = [corners[(start + 1 + int(rng.integers(len(corners) - 1))) % len(corners)] for start in starts]
        grid = LatticeSpace((self.shape, self.shape), boundary='fixed')
        walkers = WalkerElement(
            'walkers',
            goal_x=np.array([float(goal[0]) for goal in goals]),
            goal_y=np.array([float(goal[1]) for goal in goals]),
            attraction=self.attraction,
            width=float(self.shape),
            height=float(self.shape),
            values={'x': [corners[start][0] for start in starts], 'y': [corners[start][1] for start in starts]},
            n_members=self.n_walkers,
            space=grid,
        )
        ground = GroundElement('ground', space=LatticeSpace((self.shape, self.shape), boundary='reflecting'))
        self.system_ = System(
            self.label,
            systems=[
                System('people', elements=[walkers], space=grid),
                System(
                    'land',
                    elements=[ground],
                    interactions=[
                        Interaction(
                            'fading',
                            roles={'target': 'ground'},
                            params={'T': self.T},
                            laws=lambda s: [RateLaw(s.target.G, -s.target.G / self._get_durability(s))],
                        ),
                        Interaction(
                            'spreading',
                            roles={'target': 'ground'},
                            params={'D': self.D},
                            laws=lambda s: [RateLaw(s.target.V, self._get_diffusion(s) * laplacian(s.target.V))],
                        ),
                        Interaction(
                            'smoothing',
                            roles={'target': 'ground'},
                            params={'tau': self.tau},
                            laws=lambda s: [
                                RateLaw(s.target.V, (self._get_structure(s) - s.target.V) / self._get_relaxation(s)),
                            ],
                        ),
                    ],
                ),
            ],
            interactions=[
                MovementInteraction(
                    'walk',
                    target='people/walkers',
                    step=self._get_step,
                    condition=self._walks,
                    schedule='member',
                ),
                Interaction(
                    'footprints',
                    roles={'target': 'people/walkers', 'ground': 'land/ground'},
                    laws=lambda s: [UpdateLaw(s.target, self._deposit_footprint)],
                ),
                BirthDeathInteraction(
                    'renewal',
                    target='people/walkers',
                    death=self._waits,
                    renew=True,
                    values=self._get_goal,
                    schedule='member',
                ),
                Interaction(
                    'arrival',
                    roles={'target': 'people/walkers'},
                    laws=lambda s: [UpdateLaw(s.target, self._arrive)],
                ),
            ],
        )
