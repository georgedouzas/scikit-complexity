"""
# Game of Life on a small-world network

The Game of Life is a rule on the eight Moore neighbours of every cell, so it runs on any network whose nodes have eight
neighbours. Rewiring the Moore lattice of a torus by swapping the ends of random pairs of links keeps every degree at
eight and adds shortcuts, a small-world network, and the density of life the automaton settles at changes with the
fraction of rewired links.
"""

# %%
# The torus has 50 by 50 cells, three in ten alive at the start, and the network is not rewired, so the run is the Game
# of Life itself. The default blueprint shows the density of live cells.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system, expect_error
from shared.computer_science.automata import BinaryCellElement, LifeRuleInteraction
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import both, either, neighbors, where
from skcomplex.core.components.spaces import LatticeSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ParameterError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import AnyArray, Observable, Role, check_random_state

MOORE_OFFSETS = ((0, 1), (1, -1), (1, 0), (1, 1))
BIRTH, SURVIVAL = 3, 2


class NetworkLifeInteraction(Interaction):
    """Rules of Conway's Game of Life on the nodes of a network.

    A dead cell with three live neighbours comes to life, a live cell with two or three live neighbours survives, and
    every other cell is dead at the next step. The neighbours are those of the node on the network.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rules update.
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next state of every cell, read from its live neighbours, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        alive = context.target.alive
        live = neighbors(context.target.other.alive)
        born_or_kept = either(live == BIRTH, both(alive == 1, live == SURVIVAL))
        self.laws_: list[BaseLaw] = [UpdateLaw(alive, where(born_or_kept, 1, 0))]


def _get_alive_fraction(alive: AnyArray) -> float:
    """Return the fraction of live cells."""
    return float(np.mean(np.asarray(alive, dtype=float)))


class SmallWorldLifeSystem(BaseSystem):
    """Conway's Game of Life on a small-world network.

    The network is rewired from the Moore lattice of a torus.

    Every cell is a node linked to its eight Moore neighbours. The rewiring cuts two random links and joins the four
    loose ends the other way, which keeps every node at eight neighbours, and repeats it `p` times half the number of
    links, so a fraction of about `p` of the links becomes shortcuts across the torus. The rules of life are the same on
    the network: a dead cell with three live neighbours comes to life, and a live cell with two or three survives. For
    `p = 0` the network is the lattice and the automaton is the Game of Life, and the shortcuts change the density of
    live cells it settles at, which serves as an order parameter of the rewiring. The system has the cells
    `cells.alive`, one per node in row-major order of the torus. Its standard observable `density` is the fraction of
    live cells.

    Args:
        shape:
            The number of rows and columns of the torus.

        p:
            The rewiring probability, the fraction of the links rewired.

        density:
            The probability that a cell starts alive.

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

    Raises:
        ParameterError:
            The rewiring probability is outside `[0, 1]`.

    References:
        - Watts and Strogatz 1998
        - Gros 2015
    """

    _topics = ('network', 'life', 'small world', 'emergence')
    _observables = (Observable('density', group='cells', variable='alive', kind=_get_alive_fraction),)

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        p: float = 0.0,
        density: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.p = p
        self.density = density

    @staticmethod
    def _get_moore_torus(shape: Sequence[int]) -> nx.Graph:
        """Return the graph of the cells of a torus.

        Each cell is linked to its eight Moore neighbours, in row-major order.
        """
        rows, columns = shape
        graph = nx.Graph()
        graph.add_nodes_from(range(rows * columns))
        for row in range(rows):
            for column in range(columns):
                for down, right in MOORE_OFFSETS:
                    graph.add_edge(row * columns + column, (row + down) % rows * columns + (column + right) % columns)
        return graph

    def _build_system(self) -> System:
        """Return the system of the cells on a rewired Moore torus and the rules of life."""
        if not 0 <= self.p <= 1:
            error_msg = f'The rewiring probability is {self.p!r}. Give a number in [0, 1].'
            raise ParameterError(error_msg)
        rng = check_random_state(self.random_state)
        graph = self._get_moore_torus(self.shape)
        swaps = round(self.p * graph.number_of_edges() / 2)
        if swaps:
            nx.double_edge_swap(graph, nswap=swaps, max_tries=100 * swaps, seed=int(rng.integers(2**31)))
        alive = (rng.random(graph.number_of_nodes()) < self.density).astype(float)
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=alive, space=NetworkSpace(graph))],
            interactions=[NetworkLifeInteraction('life', target='cells')],
        )


SYSTEM = 'small_world_life'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = SmallWorldLifeSystem(random_state=0).prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Density against the rewiring probability
# ----------------------------------------
# The settled density of live cells is the order parameter. A few shortcuts should lower it below the lattice value,
# since they break the gliders and oscillators that keep the lattice alive, while a fully random network of degree
# eight should sustain a much denser, disordered life.

probabilities = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
densities = [
    np.mean(
        [
            SmallWorldLifeSystem(p=p, random_state=seed)
            .set_params(random_state=0)
            .prepare()
            .simulate(horizon=150)
            .get_values('cells.alive')[-50:]
            .mean()
            for seed in range(3)
        ],
    )
    for p in probabilities
]
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogx([max(p, 1e-3) for p in probabilities], densities, marker='o')
ax.set_xlabel('rewiring probability p (0 drawn at 0.001)')
ax.set_ylabel('settled density of live cells')
ax.set_title('Life on a small world')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, on the unrewired Moore network it follows the Game of Life on
# the torus, rewiring keeps every degree at 8 while a random network sustains far more life, and a rewiring
# probability above 1 is rejected.


def _life(cells, until):
    """Return the run of Conway's Life from given cells, built from the shared cells and life rule."""
    board = BinaryCellElement('cells', alive=np.asarray(cells, dtype=float).ravel(), space=LatticeSpace(cells.shape))
    rule = LifeRuleInteraction('rule', target='cells', born=(3,), survive=(2, 3))
    return System(elements=[board], interactions=[rule]).prepare().simulate(horizon=np.arange(until + 1.0))


check_system(SmallWorldLifeSystem(random_state=0))

network = SmallWorldLifeSystem(random_state=0).prepare().simulate(horizon=40)
alive = network.get_values('cells.alive')
lattice = _life(alive[0].reshape(50, 50), 40)
assert np.array_equal(lattice.get_lattice('cells.alive')[-1].ravel(), alive[-1])

graph = SmallWorldLifeSystem(shape=(20, 20), p=0.5, random_state=0).prepare().system_.elements[0].space.graph
assert {degree for _, degree in graph.degree()} == {8}
densities = [
    SmallWorldLifeSystem(p=p, random_state=0).prepare().simulate(horizon=150).get_values('cells.alive')[-50:].mean()
    for p in (0.0, 1.0)
]
assert densities[0] < 0.15
assert densities[1] > 0.3

with expect_error(ParameterError, 'rewiring probability'):
    SmallWorldLifeSystem(p=1.5, random_state=0).prepare()
