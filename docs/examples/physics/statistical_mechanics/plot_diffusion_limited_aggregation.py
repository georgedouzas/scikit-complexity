"""
# Diffusion-limited aggregation

Random walkers wander on a grid and stick for good when they touch the aggregate grown from a seed at the centre.
The tips of the aggregate catch the walkers before they can reach the fjords between the branches, so the tips grow
fastest and the aggregate becomes a branched, tenuous fractal. The view shows the walkers on a 101 x 101 grid, the
stuck ones bright, with the aggregate branching out from the centre.
"""

# %%
# The example builds `DiffusionLimitedAggregationSystem` with 800 walkers, the seed included, scattered over a periodic
# grid of side 101. The observer saves every tenth step with the default blueprint, whose primary view shows the walkers
# colored by whether they are stuck.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


@runtime_checkable
class WalkerView(AgentViewProtocol, Protocol):
    """Walker of diffusion-limited aggregation as rules see it.

    The walker holds whether it belongs to the aggregate.

    Args:
        agent:
            The Mesa agent.

        stepper:
            The stepper that runs the system.
    """

    stuck: float


class WalkerElement(Element):
    """Random walkers of diffusion-limited aggregation at the cells `(x, y)`.

    A `StickingWalkInteraction` moves the walkers and sticks them to the aggregate.

    Args:
        label:
            The label of the agent or group.

        stuck:
            Whether the walker belongs to the aggregate.

        x:
            The first coordinate of the cell of the walker.

        y:
            The second coordinate of the cell of the walker.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The grid of the walkers, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'stuck', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        stuck: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        x: object = 0,
        y: object = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.stuck = stuck
        self.x = x
        self.y = y


class StickingWalkInteraction(Interaction):
    """Random walk of walkers that stick when they reach the aggregate.

    Every free walker joins the aggregate when a stuck walker is on a neighbouring cell, and otherwise steps to a
    random neighbouring cell. It is a particle of soot that joins a cluster, a metal ion that deposits on an electrode,
    or a bacterium that settles on a colony.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the walk of the walkers.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self._walk)]

    def _walk(self, agent: WalkerView, system: SystemView) -> None:
        """Stick next to the aggregate, or step to a random neighbouring cell.

        Args:
            agent:
                The walker.

            system:
                The system.
        """
        if agent.stuck:
            return
        if any(isinstance(other, WalkerView) and other.stuck for other in agent.get_neighbors()):
            agent.stuck = 1.0
            return
        cells = agent.get_neighbor_cells()
        agent.move_to(cells[int(system.random_state.integers(len(cells)))])


class DiffusionLimitedAggregationSystem(BaseSystem):
    """Diffusion-limited aggregation on a periodic grid.

    Random walkers stick to a seed at the center.

    Walkers that touch the aggregate join it, so the tips of the aggregate catch most walkers and it grows into a
    branched fractal of dimension about 1.7. The system has the agent group `walkers`.

    Args:
        n_walkers:
            The number of walkers, the seed included.

        shape:
            The side of the grid.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial cells of the walkers.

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
        - Witten and Sander 1981
        - Charbonneau 2017
    """

    _topics = ('agents', 'aggregation', 'fractal', 'random walk')

    def __init__(
        self,
        *,
        n_walkers: int = 400,
        shape: int = 41,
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
        self.n_walkers = n_walkers
        self.shape = shape

    def _build_system(self) -> System:
        """Return the walkers at random cells around a seed at the center."""
        rng = check_random_state(self.random_state)
        middle = self.shape // 2
        cells = rng.integers(0, self.shape, (self.n_walkers, 2))
        cells[0] = middle
        stuck = np.zeros(self.n_walkers)
        stuck[0] = 1.0
        walkers = WalkerElement(
            'walkers',
            stuck=stuck,
            x=cells[:, 0],
            y=cells[:, 1],
            n_members=self.n_walkers,
            space=LatticeSpace((self.shape, self.shape), boundary='periodic', metric='manhattan'),
        )
        return System(
            self.label,
            elements=[walkers],
            interactions=[StickingWalkInteraction('walk', target='walkers')],
        )


SYSTEM = 'diffusion_limited_aggregation'

system = DiffusionLimitedAggregationSystem(n_walkers=800, shape=101, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 10.0)

# %%
# Fractal dimension from the mass-radius relation
# -----------------------------------------------
# The number of stuck walkers within a distance `r` of the seed grows as `r^d_f`, with the fractal dimension
# `d_f = 1.71` of two-dimensional diffusion-limited aggregation, well below the dimension 2 of a compact cluster.
# The counts of the final aggregate, fitted over the inner half of its radii, should follow a power law with a slope
# near this value and well below 2, and level off beyond the tips of the aggregate.

final = trajectory.get_agents('walkers', len(trajectory.times) - 1)
stuck = final.locations[final.values['stuck'] > 0].astype(float)
distances = np.linalg.norm(stuck - 50, axis=1)
radii = np.arange(2, int(distances.max()) + 1)
mass = np.array([(distances <= radius).sum() for radius in radii])
fitted = slice(1, len(radii) // 2)
slope = np.polyfit(np.log(radii[fitted]), np.log(mass[fitted]), 1)[0]
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(radii, mass, 'o', markersize=3, label=f'aggregate of {len(stuck)} walkers, slope {slope:.2f}')
ax.loglog(radii, mass[fitted][0] * (radii / radii[fitted][0]) ** 1.71, '--', color='black', label='r^1.71')
ax.loglog(radii, mass[fitted][0] * (radii / radii[fitted][0]) ** 2, ':', color='gray', label='compact, r^2')
ax.set_xlabel('distance r from the seed')
ax.set_ylabel('stuck walkers within r')
ax.set_title('The aggregate is a fractal of dimension near 1.7')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the aggregate grows with every stuck walker touching
# another stuck walker.

check_system(DiffusionLimitedAggregationSystem(n_walkers=800, shape=101, random_state=0))
run = DiffusionLimitedAggregationSystem(n_walkers=200, shape=31, random_state=0).prepare().simulate(horizon=100)
agents = run.get_agents('walkers', 100)
cells = {tuple(location) for location, stuck in zip(agents.locations, agents.values['stuck'], strict=True) if stuck}
assert len(cells) > 20
steps = ((0, 1), (1, 0), (0, -1), (-1, 0))
assert all(any(((x + dx) % 31, (y + dy) % 31) in cells for dx, dy in steps) for x, y in cells)
