"""
# Random walker epidemics

One sick walker among a thousand random walkers starts a deadly epidemic. The sick infect the walkers they meet and
die some steps later, so the disease spreads outwards as a front, like a forest fire, and burns out behind it.
"""

# %%
# The example builds `RandomWalkerEpidemicsSystem` with a thousand walkers on a 64 by 64 grid. The observer saves every
# step with the default blueprint, whose primary view shows the walkers on the grid.

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.biology.epidemiology_agents import (
    HealthView,
    WalkerView,
    count_held,
    get_initial_health,
    get_rule,
)
from shared.checks import check_system
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace, NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

HEALTHY, SICK, DECEASED = 0.0, 1.0, 2.0


class WalkerElement(Element):
    """Random walker that carries a deadly disease, of Charbonneau's epidemic system.

    In its own activation, a living walker moves to a neighbouring cell or node with probability `travel` by a
    `MovementInteraction`, and a rule of the walker on its cell makes a sick walker infect every healthy walker of
    its cell with probability `infection`. Another rule kills a sick walker after a
    residence of a number of steps. Health is 0 healthy, 1 sick, or 2 dead.

    Args:
        label:
            The label of the agent or group.

        health:
            The health state.

        values:
            Further values by name, such as the cells `x` and `y` or the node `node` of the members.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid or network the members live on, or `None`.
    """

    _visual = ('agents', {'color_by': 'health', 'color_range': (0.0, 2.0)})

    def __init__(
        self,
        label: str,
        *,
        health: Annotated[float | Array, NN] = HEALTHY,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.health = health


class RandomWalkerEpidemicsSystem(BaseSystem):
    """Random walkers among whom one sick walker starts a deadly epidemic.

    The walkers move on a grid or on a network.

    Sick walkers infect the walkers they meet in a cell and die `lifetime` steps later, so the epidemic spreads as a
    front like a forest fire and burns out. Above a critical density of walkers it percolates across the grid. On a
    network, such as a small world of cities, walkers travel along edges and long links carry the disease far. The
    system has the group `walkers`.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        walkers:
            The number of walkers.

        lifetime:
            The number of steps a walker lives after its infection.

        infection:
            The probability that a sick walker infects a healthy walker of its cell at every step.

        travel:
            The probability of moving at every step.

        graph:
            A NetworkX graph whose nodes the walkers occupy instead of the grid, or `None` for the grid.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial places and the first sick walker.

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
        - Charbonneau 2017
    """

    _topics = ('agents', 'grid', 'network', 'random walk', 'percolation')

    @staticmethod
    def _infect_cellmates(
        agent: HealthView,
        system: SystemViewProtocol,
        *,
        source: float,
        destination: float,
        probability: Callable[[AgentViewProtocol, AgentViewProtocol, SystemViewProtocol], float],
    ) -> None:
        """Let an agent infect the members of its cell that hold `source`, each with its probability."""
        if not agent.alive:
            return
        infected = [
            other
            for other in cast(list[HealthView], agent.get_agents_here(agent.group))
            if other is not agent
            and float(other.health) == source
            and bool(system.random_state.random() < float(probability(other, agent, system)))
        ]
        for other in infected:
            other.health = destination

    def _infect(self, walker: HealthView, system: SystemViewProtocol) -> None:
        """Let a walker infect the healthy walkers of its cell, with the probability `infection` when it is sick."""
        self._infect_cellmates(
            walker,
            system,
            source=HEALTHY,
            destination=SICK,
            probability=self._get_walker_infection,
        )

    def _die(self, walker: HealthView, system: SystemViewProtocol) -> None:
        """Kill a sick walker once it has been sick for `lifetime` steps, rounded up."""
        if not walker.alive:
            return
        held = count_held(walker, system, 'death')
        if float(walker.health) == SICK and held + 1 >= math.ceil(system.get_parameter('lifetime')):
            walker.health = DECEASED

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (64, 64),
        walkers: int = 1000,
        lifetime: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        infection: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        travel: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        graph: object = None,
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
        self.walkers = walkers
        self.lifetime = lifetime
        self.infection = infection
        self.travel = travel
        self.graph = graph

    @staticmethod
    def _is_living_walker(agent: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an agent is a living walker.

        A living walker walks.
        """
        return isinstance(agent, WalkerView) and agent.health != DECEASED

    @staticmethod
    def _get_walker_step(agent: AgentViewProtocol, destination: object, system: SystemViewProtocol) -> float:
        """Return the probability `travel` that a walker takes its step."""
        return system.get_parameter('travel') if isinstance(agent, WalkerView) else 0.0

    @staticmethod
    def _get_walker_infection(agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability that a walker of the cell infects a healthy walker.

        The probability is `infection` when the walker is sick.
        """
        return system.get_parameter('infection') if isinstance(other, WalkerView) and other.health == SICK else 0.0

    def _build_system(self) -> System:
        """Return the system of random walkers among whom a sick walker starts an epidemic."""
        rng = check_random_state(self.random_state)
        if self.graph is None:
            cells = rng.integers(0, list(self.shape), size=(self.walkers, 2))
            places: dict[str, object] = {'x': cells[:, 0], 'y': cells[:, 1]}
            space: LatticeSpace | NetworkSpace = LatticeSpace(
                self.shape,
                boundary='fixed',
                metric='manhattan',
            )
        else:
            nodes = list(nx.nodes(self.graph))
            places = {'node': np.array([nodes[int(pick)] for pick in rng.integers(0, len(nodes), size=self.walkers)])}
            space = NetworkSpace(self.graph)
        health = get_initial_health(self.walkers, 1, rng, SICK)
        group = WalkerElement(
            'walkers',
            health=health,
            values=places,
            n_members=self.walkers,
            space=space,
        )
        interactions = [
            MovementInteraction(
                'walk',
                target='walkers',
                condition=self._is_living_walker,
                accept=self._get_walker_step,
                schedule='member',
                params={'travel': self.travel},
            ),
            get_rule('infection', 'walkers', self._infect, {'infection': self.infection}),
            get_rule('death', 'walkers', self._die, {'lifetime': self.lifetime}),
        ]
        return System(self.label, elements=[group], interactions=interactions, space=space)


SYSTEM = 'random_walker_epidemics'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    RandomWalkerEpidemicsSystem(walkers=1000, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(300.0))
)

# %%
# Density threshold
# -----------------
# Above a critical density of walkers the epidemic should percolate and kill a large share of them, while below it
# the disease should die out after a few victims.


def dead_share(walkers, seed):
    """Return the share of walkers dead at the end of a run."""
    run = RandomWalkerEpidemicsSystem(walkers=walkers, random_state=seed).prepare().simulate(horizon=np.arange(301.0))
    final = run.get_agents('walkers', len(run.times) - 1)
    return np.mean(final.values['health'] == 2)


counts = [100, 250, 500, 1000, 2000]
shares = [np.mean([dead_share(count, seed) for seed in range(3)]) for count in counts]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.array(counts) / 64**2, shares, 'o-')
ax.set_xscale('log')
ax.set_xlabel('walkers per cell')
ax.set_ylabel('share of walkers dead after 300 steps')
ax.set_title('Dense populations let the epidemic spread')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and sick walkers infect others and fall dead, on a grid and on
# a network.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, random_state=None):
    """Return the trajectory of a system run until a time, seeded when it holds no seed of its own."""
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


def _health(trajectory, group, frame):
    """Return the health of the agents of a group at a frame."""
    return trajectory.get_agents(group, frame).values['health']


check_system(RandomWalkerEpidemicsSystem(walkers=1000, random_state=0))
grid = _run_until(RandomWalkerEpidemicsSystem(shape=(32, 32), walkers=400, random_state=0), 100, random_state=0)
assert np.sum(_health(grid, 'walkers', 100) == 2) > 1
world = nx.watts_strogatz_graph(30, 4, 0.1, seed=0)
built = RandomWalkerEpidemicsSystem(walkers=300, graph=world, infection=0.5, random_state=0).prepare().system_
network = _run_until(built, 60, random_state=0)
assert np.sum(_health(network, 'walkers', 60) > 0) > 10
assert '\nReferences:\n' in str(RandomWalkerEpidemicsSystem.__doc__)
