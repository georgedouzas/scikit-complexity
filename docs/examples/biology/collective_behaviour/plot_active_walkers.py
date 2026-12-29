"""
# Active walkers

Walkers cross a green between its corners. They prefer existing trails to the direct way, and trails fade unless they
are used, so instead of a lawn worn evenly a few shared trails emerge that bundle the routes between the corners.
"""

# %%
# The example builds `ActiveWalkersSystem` with twenty walkers on a green of 30 by 30 cells. The observer saves every
# second step with the default blueprint, whose primary view is the image of the trails.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import BirthDeathInteraction, MovementInteraction
from skcomplex.analysis import distribution
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, check_random_state

TRAIL = 'land/ground.V'


class GroundElement(Element):
    """Ground whose structure `G` is raised by footprints and recovers.

    A trail potential `V` smooths the structure.

    The structure relaxes back to bare ground as `G' = -G / T`, and walkers add footprints. The trail potential
    follows `V' = D ΔV + (G - V) / tau`, so it settles to the structure smoothed over a length `sqrt(D tau)`, the
    distance from which walkers notice a trail. The element holds the states and their constants, and the system adds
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
    """View of a walker, with its states and constants as attributes.

    The rules of `WalkerElement` read them with checked types.
    """

    goal_x: float
    goal_y: float
    arrived: float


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

        constants:
            Further values by name, such as the cells `x` and `y` of the walkers, or `None`.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The grid the walkers walk on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {'color_by': 'goal_x'})

    def __init__(
        self,
        label: str,
        *,
        goal_x: float | Array = 0.0,
        goal_y: float | Array = 0.0,
        arrived: Annotated[float | Array, FiniteEnumeratedSet([0, 1])] = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.arrived = arrived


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

        directedness:
            How strongly the walkers head for their goals.

        intensity:
            The footprint on bare ground.

        G_max:
            The largest ground structure.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the starting corners and goals.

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
        - Helbing, Keltsch, and Molnár 1997
        - arXiv:cond-mat/0012229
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
        directedness: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        intensity: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        G_max: Annotated[float, RealSet.open(0, oo)] = 5.0,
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
        self.n_walkers = n_walkers
        self.attraction = attraction
        self.T = T
        self.D = D
        self.tau = tau
        self.directedness = directedness
        self.intensity = intensity
        self.G_max = G_max

    @staticmethod
    def _get_corners(width: int, height: int) -> list[tuple[int, int]]:
        """Return the four corner cells of a grid, the entry points of the walkers."""
        return [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]

    @staticmethod
    def _get_durability(namespace: SimpleNamespace) -> Expression:
        """Return the durability `T` of trails.

        It is the time over which the structure fades to bare ground.
        """
        durability: Expression = namespace.get_value('T')
        return durability

    @staticmethod
    def _get_diffusion(namespace: SimpleNamespace) -> Expression:
        """Return the diffusion coefficient `D` of the trail potential."""
        coefficient: Expression = namespace.get_value('D')
        return coefficient

    @staticmethod
    def _get_structure(namespace: SimpleNamespace) -> Expression:
        """Return the ground structure `G`, the goal of the trail potential."""
        structure: Expression = namespace.get_value('ground.G')
        return structure

    @staticmethod
    def _get_relaxation(namespace: SimpleNamespace) -> Expression:
        """Return the relaxation time `tau` of the trail potential."""
        time: Expression = namespace.get_value('tau')
        return time

    def _get_goal(self, walker: AgentViewProtocol | None, system: SystemViewProtocol) -> dict[str, object]:
        """Return a random entry point other than the cell of a walker as its goal."""
        if not isinstance(walker, WalkerView):
            return {}
        here = cast('tuple[int, int]', walker.location)
        goals = [corner for corner in self._get_corners(self.shape, self.shape) if corner != here]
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

    def _get_step(self, walker: AgentViewProtocol, system: SystemViewProtocol) -> object:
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
        heading = goal / max(float(np.hypot(*goal)), 1e-12) + system.get_constant('attraction') * slope
        alignment = steps @ heading / (lengths * max(float(np.hypot(*heading)), 1e-12))
        weights = np.exp(system.get_constant('directedness') * (alignment - alignment.max()))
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

        The footprint is `intensity (1 - G / G_max)`, with the constants of the footprints.
        """
        if not isinstance(walker, WalkerView):
            return 0.0
        structure = system.get_field('ground.G', cell) / system.get_constant('G_max')
        return system.get_constant('intensity') * (1 - structure)

    def _deposit_footprint(self, walker: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Leave the footprint of a walker that stepped on the ground of its cell."""
        cell = walker.location_key
        if not walker.alive or not self._has_stepped(walker, cell, system):
            return
        system.deposit('ground.G', cell, self._get_footprint(walker, cell, system))

    def _build_system(self) -> System:
        """Return active walkers who wear a system of trails into a green."""
        rng = check_random_state(self.random_state)
        corners = self._get_corners(self.shape, self.shape)
        starts = rng.integers(len(corners), size=self.n_walkers)
        goals = [corners[(start + 1 + int(rng.integers(len(corners) - 1))) % len(corners)] for start in starts]
        grid = LatticeSpace((self.shape, self.shape), boundary='fixed')
        walkers = WalkerElement(
            'walkers',
            goal_x=np.array([float(goal[0]) for goal in goals]),
            goal_y=np.array([float(goal[1]) for goal in goals]),
            constants={'x': [corners[start][0] for start in starts], 'y': [corners[start][1] for start in starts]},
            n_members=self.n_walkers,
            space=grid,
        )
        ground = GroundElement('ground', space=LatticeSpace((self.shape, self.shape), boundary='reflecting'))
        return System(
            self.label,
            components=[
                MovementInteraction(
                    'walk',
                    target='people/walkers',
                    step=self._get_step,
                    condition=self._walks,
                    schedule='member',
                    constants={'attraction': self.attraction, 'directedness': self.directedness},
                ),
                Interaction(
                    'footprints',
                    roles={'target': 'people/walkers', 'ground': 'land/ground'},
                    laws=lambda s: [DynamicLaw(target=s.get_value('people/walkers'), update=self._deposit_footprint)],
                    constants={'intensity': self.intensity, 'G_max': self.G_max},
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
                    laws=lambda s: [DynamicLaw(target=s.get_value('people/walkers'), update=self._arrive)],
                ),
                System('people', components=[walkers], space=grid),
                System(
                    'land',
                    components=[
                        ground,
                        Interaction(
                            'fading',
                            constants={'T': self.T},
                            laws=lambda s: [
                                DynamicLaw(
                                    target=s.get_value('ground.G'),
                                    rate=-s.get_value('ground.G') / self._get_durability(s),
                                ),
                            ],
                        ),
                        Interaction(
                            'spreading',
                            constants={'D': self.D},
                            laws=lambda s: [
                                DynamicLaw(
                                    target=s.get_value('ground.V'),
                                    rate=self._get_diffusion(s) * laplacian(s.get_value('ground.V')),
                                ),
                            ],
                        ),
                        Interaction(
                            'smoothing',
                            constants={'tau': self.tau},
                            laws=lambda s: [
                                DynamicLaw(
                                    target=s.get_value('ground.V'),
                                    rate=(self._get_structure(s) - s.get_value('ground.V')) / self._get_relaxation(s),
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        )


SYSTEM = 'active_walkers'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    ActiveWalkersSystem(shape=30, n_walkers=20, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(301), observers=[observer])
)

# %%
# Trails concentrate the wear
# ---------------------------
# If the walkers spread evenly the wear of the green would be uniform, with a Gini coefficient near zero. As the
# trails form and the walkers share them, the Gini coefficient of the trail field should settle well above that.

trails = trajectory.get_lattice('land/ground.G')
concentration = [distribution(frame.ravel(), kind='gini').gini for frame in trails]
fig, (image, inequality) = plt.subplots(1, 2, figsize=(11, 4.5))
image.imshow(trails[-1], cmap='Greens', origin='lower')
image.set_title(f'Trails at step {trajectory.times[-1]:.0f}')
image.set_xlabel('x')
image.set_ylabel('y')
inequality.plot(trajectory.times, concentration)
inequality.set_ylim(0, 1)
inequality.set_xlabel('step')
inequality.set_ylabel('Gini coefficient of the trails')
inequality.set_title(f'Wear stays concentrated: Gini {concentration[-1]:.2f}')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and walkers attracted to trails wear fewer cells of the green
# than walkers who ignore them.

check_system(ActiveWalkersSystem(shape=30, n_walkers=20, random_state=0))

worn = []
for attraction in (0.0, 1.0):
    run = (
        ActiveWalkersSystem(attraction=attraction, random_state=0)
        .prepare()
        .system_.set_params(random_state=0)
        .prepare()
        .simulate(horizon=np.arange(301.0))
    )
    worn.append(int((run.get_values('land/ground.G')[-1] > 0.5).sum()))
assert worn[1] < 0.8 * worn[0]
