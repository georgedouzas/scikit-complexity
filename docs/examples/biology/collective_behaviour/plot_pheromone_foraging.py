"""
# Pheromone foraging

Ants leave the nest at the left and search at random until they find the food at the right. Each ant that carries
food home lays pheromone on its way, other ants follow the scent, and a trail forms between nest and food: stigmergy,
coordination through marks left in the environment.
"""

# %%
# The example builds `PheromoneForagingSystem` with forty ants on a grid of 40 by 20 cells. The observer saves every
# third step with the default blueprint, whose primary view is the image of the pheromone.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.biology.stigmergy import EvaporationInteraction
from shared.checks import check_system
from shared.general.agents import MovementInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

PHEROMONE = 'ground/pheromone.level'


class PheromoneElement(Element):
    """Pheromone of one cell of the ground.

    It is a level that diffuses to the neighbouring cells and evaporates.

    The element holds the level. The system adds the diffusion `D laplacian(level)` and the evaporation
    `-evaporation level` as interactions, which hold the constants.

    Args:
        label:
            The label of the element or the lattice field.

        level:
            The initial level of pheromone.

        space:
            The lattice whose cells hold the pheromone, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.level = level


@runtime_checkable
class AntView(AgentViewProtocol, Protocol):
    """View of an ant, with its states as attributes.

    The rules of `AntElement` read them with checked types.
    """

    carrying: float
    arrived: float


class AntElement(Element):
    """Ant that searches for food guided by pheromone and carries food home.

    It marks the way home with pheromone.

    A searching ant moves to a neighbouring cell with a probability that grows with its pheromone and, by `outward`,
    with its distance from the nest, as a scent of the nest would, and picks up food within a radius of the food. A
    carrying ant walks straight home, deposits pheromone on every cell it enters, and drops the food at the nest. The
    system adds the walk home, the deposit, the search, the pick-up and drop, and the arrival as member interactions,
    and an ant picks up or drops food the step after it arrives.

    Args:
        label:
            The label of the agent or group.

        carrying:
            Whether the ant carries food.

        arrived:
            Whether the ant stood at the nest with food, or near the food without it, at the end of the previous step.

        values:
            Further values by name, such as the cells `x` and `y` of the ants, or `None`.

        n_members:
            The number of ants, or `None` for one.

        space:
            The grid the ants walk on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {'color_by': 'carrying', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        carrying: Annotated[float, FiniteEnumeratedSet([0, 1])] = 0.0,
        arrived: Annotated[float, FiniteEnumeratedSet([0, 1])] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.carrying = carrying
        self.arrived = arrived


class PheromoneForagingSystem(BaseSystem):
    """Ants that find food and lay a pheromone trail home, which other ants follow.

    It is stigmergy.

    The ants live on a grid and the pheromone on a lattice of the same shape, as two partitions of a co-simulation that
    exchange the field and the deposits at every step. The nest is near the left edge and the food near the right. The
    system has the ants `colony/ants` and the pheromone `ground/pheromone.level`.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        n_ants:
            The number of ants, which start at the nest.

        D:
            The diffusion of the pheromone.

        evaporation:
            The evaporation rate of the pheromone.

        attraction:
            How strongly pheromone draws searching ants.

        outward:
            How strongly searching ants move away from the nest.

        food_radius:
            The distance from the food within which ants pick it up.

        deposit:
            The pheromone an ant deposits per step home.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Argun et al. 2021
        - Carmichael and Hadžikadić 2019
    """

    _topics = ('field', 'agents', 'stigmergy', 'co-simulation')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (40, 20),
        n_ants: int = 40,
        D: float = 0.05,
        evaporation: float = 0.05,
        attraction: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        outward: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        food_radius: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        deposit: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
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
        self.n_ants = n_ants
        self.D = D
        self.evaporation = evaporation
        self.attraction = attraction
        self.outward = outward
        self.food_radius = food_radius
        self.deposit = deposit

    @staticmethod
    def _get_diffusion(namespace: SimpleNamespace) -> Expression:
        """Return the diffusion coefficient `D` of the pheromone."""
        coefficient: Expression = namespace.D
        return coefficient

    def _get_nest(self) -> tuple[int, int]:
        """Return the cell of the nest, near the left edge."""
        return 5, self.shape[1] // 2

    def _get_food(self) -> tuple[int, int]:
        """Return the cell of the food, near the right edge."""
        return self.shape[0] - 6, self.shape[1] // 2

    def _is_homing(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an ant carries food away from the nest.

        Such an ant walks home.
        """
        del system
        return isinstance(ant, AntView) and bool(ant.carrying) and ant.location != self._get_nest()

    def _searches(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an ant without food stands farther than `food_radius` from the food.

        Such an ant searches.
        """
        if not isinstance(ant, AntView) or ant.carrying:
            return False
        x, y = cast('tuple[int, int]', ant.location)
        food = self._get_food()
        return bool(np.hypot(x - food[0], y - food[1]) > system.get_constant('search.food_radius'))

    def _get_home_step(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> object:
        """Return the cell one step straight toward the nest."""
        del system
        if not isinstance(ant, AntView):
            return None
        x, y = cast('tuple[int, int]', ant.location)
        nest = self._get_nest()
        return x + int(np.sign(nest[0] - x)), y + int(np.sign(nest[1] - y))

    def _get_search_step(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> object:
        """Return a neighbouring cell drawn with a weight growing with its pheromone.

        The weight also grows with the distance of the cell from the nest.
        """
        if not isinstance(ant, AntView):
            return None
        x, y = cast('tuple[int, int]', ant.location)
        nest = self._get_nest()
        cells = cast('list[tuple[int, int]]', list(ant.get_neighbor_cells()))
        distance = np.hypot(x - nest[0], y - nest[1])
        weights = np.asarray(
            [
                (1.0 + system.get_constant('attraction') * system.get_field(PHEROMONE, cell))
                * np.exp(system.get_constant('outward') * (np.hypot(cell[0] - nest[0], cell[1] - nest[1]) - distance))
                for cell in cells
            ],
        )
        return cells[int(system.random_state.choice(len(cells), p=weights / weights.sum()))]

    @staticmethod
    def _carries(ant: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> bool:
        """Return whether an ant carries food and walked home in its activation.

        Such an ant marks its cell with pheromone.
        """
        del cell, system
        return isinstance(ant, AntView) and bool(ant.carrying) and not ant.arrived

    @staticmethod
    def _get_deposit(ant: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> float:
        """Return the pheromone `deposit` of the marking that an ant leaves on its cell."""
        del cell
        return float(system.get_constant('deposit')) if isinstance(ant, AntView) else 0.0

    def _mark(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Leave the pheromone of an ant that carries food on the ground of its cell."""
        cell = ant.location_key
        if not ant.alive or not self._carries(ant, cell, system):
            return
        system.deposit('pheromone.level', cell, self._get_deposit(ant, cell, system))

    @staticmethod
    def _get_carrying(ant: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return whether an ant carries food next.

        The step after arriving, it takes food or drops it at the nest.
        """
        if not isinstance(ant, AntView):
            return 0.0
        return float(not ant.carrying) if ant.arrived else float(ant.carrying)

    def _get_arrived(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return whether an ant arrived at the end of its turn.

        It arrived when it stands at the nest with food, or near the food without it.
        """
        if not isinstance(ant, AntView):
            return 0.0
        return float(not self._is_homing(ant, system) and not self._searches(ant, system))

    def _carry(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Let an ant take food at the food source or drop it at the nest, the step after it arrived."""
        if isinstance(ant, AntView):
            ant.carrying = self._get_carrying(ant, system)

    def _arrive(self, ant: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Mark whether an ant arrived at the end of its turn, at the nest with food or near the food without it."""
        if isinstance(ant, AntView):
            ant.arrived = self._get_arrived(ant, system)

    def _build_system(self) -> System:
        """Return the system of ants that find food and lay a pheromone trail home."""
        nest = self._get_nest()
        grid = LatticeSpace(self.shape, boundary='fixed')
        ants = AntElement(
            'ants',
            values={'x': np.full(self.n_ants, nest[0]), 'y': np.full(self.n_ants, nest[1])},
            n_members=self.n_ants,
            space=grid,
        )
        pheromone = PheromoneElement(
            'pheromone',
            space=LatticeSpace(self.shape, boundary={'level': 'zero-flux'}),
        )
        return System(
            self.label,
            systems=[
                System('colony', elements=[ants], space=grid),
                System(
                    'ground',
                    elements=[pheromone],
                    interactions=[
                        Interaction(
                            'diffusion',
                            roles={'target': 'pheromone'},
                            constants={'D': self.D},
                            laws=lambda s: [
                                DynamicLaw(
                                    target=s.target.level,
                                    rate=self._get_diffusion(s) * laplacian(s.target.level),
                                ),
                            ],
                        ),
                        EvaporationInteraction(
                            'evaporation',
                            target='pheromone',
                            state='level',
                            evaporation=self.evaporation,
                        ),
                    ],
                ),
            ],
            interactions=[
                MovementInteraction(
                    'homing',
                    target='colony/ants',
                    step=self._get_home_step,
                    condition=self._is_homing,
                    schedule='member',
                ),
                Interaction(
                    'marking',
                    roles={'target': 'colony/ants', 'pheromone': 'ground/pheromone'},
                    laws=lambda s: [DynamicLaw(target=s.target, update=self._mark)],
                    constants={'deposit': self.deposit},
                ),
                MovementInteraction(
                    'search',
                    target='colony/ants',
                    step=self._get_search_step,
                    condition=self._searches,
                    schedule='member',
                    constants={'attraction': self.attraction, 'outward': self.outward, 'food_radius': self.food_radius},
                ),
                Interaction(
                    'carrying',
                    roles={'target': 'colony/ants'},
                    laws=lambda s: [DynamicLaw(target=s.target, update=self._carry)],
                ),
                Interaction(
                    'arrival',
                    roles={'target': 'colony/ants'},
                    laws=lambda s: [DynamicLaw(target=s.target, update=self._arrive)],
                ),
            ],
        )


SYSTEM = 'pheromone_foraging'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = (
    PheromoneForagingSystem(n_ants=40, random_state=0).prepare().simulate(horizon=np.arange(601), observers=[observer])
)

# %%
# The trail and the traffic
# -------------------------
# Once the trail forms, more ants should be carrying food at any time, and the pheromone should concentrate along the
# band between nest and food rather than spread over the grid.

frames = range(len(trajectory.times))
carrying = [np.sum(trajectory.get_agents('colony/ants', frame).values['carrying']) for frame in frames]
pheromone = trajectory.get_lattice('ground/pheromone.level')
fig, (image, traffic) = plt.subplots(1, 2, figsize=(11, 4))
image.imshow(pheromone[-1].T, cmap='magma', origin='lower', aspect='auto')
image.set_title('Pheromone at the end of the run')
image.set_xlabel('x (nest left, food right)')
image.set_ylabel('y')
traffic.plot(trajectory.times, carrying)
traffic.set_xlabel('step')
traffic.set_ylabel('ants carrying food')
traffic.set_title('Traffic rises as the trail forms')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the pheromone along the line between nest and food ends
# higher than elsewhere.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(PheromoneForagingSystem(n_ants=40, random_state=0))

run = (
    PheromoneForagingSystem().prepare().system_.set_params(random_state=0).prepare().simulate(horizon=_frames(600, 100))
)
pheromone = run.get_lattice('ground/pheromone.level')[-1]
elsewhere = np.ones(pheromone.shape, dtype=bool)
elsewhere[5:35, 9:12] = False
assert pheromone[5:35, 10].mean() > 2 * pheromone[elsewhere].mean()
assert pheromone[5:35, 10].min() > 0
