"""
# Duplication-deletion network

Every step a random node dies with its links, and a random parent is duplicated. The offspring inherits each link of
its parent with probability `inherit`, links to its parent with probability `parent`, and links to every other node
with a small probability `new`. Deaths and births balance, and the number of links settles at a steady value.
"""

# %%
# A hundred nodes start as a random graph of link probability 0.05, and every step removes one node and duplicates
# another, with `inherit = 0.5`, `parent = 0.5`, and `new = 0.01`.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import copy_links, edge, neighbors, node
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

DEGREE_VISUAL = ('sites', {'states': ['degree']})


class DuplicatingNodeElement(Element):
    """Node of the duplication-deletion network, with its degree.

    A map of the system reads the degree from the edges at the start of every step.

    Args:
        label:
            The label of the node group.

        degree:
            The number of edges of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    _visual = DEGREE_VISUAL

    def __init__(
        self,
        label: str,
        *,
        degree: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.degree = degree


class DuplicationDeletionSystem(BaseSystem):
    """The steady-state duplication-deletion network of Jensen.

    Its connectance settles at Eq. 8.84.

    The network starts as an Erdős-Rényi graph of `n_nodes` nodes and the link probability `density`. Every step a node
    drawn uniformly leaves with its links with probability `kill`, and a parent drawn uniformly among the nodes left is
    duplicated: the offspring inherits each link of the parent with probability `inherit`, joins the parent with
    probability `parent`, and joins every node the parent does not join with probability `new` (Jensen 2023, section
    8.5.1). With `kill = 1` the network keeps `N` nodes, and its connectance converges to
    `C = (new (N - 2) + parent) / (N - 1 + (new - inherit) (N - 2))`, Eq. 8.84. Accurate duplication, with `inherit`
    near 1 and `new` near 0, turns the binomial degrees of noisy duplication into a cut-off power law. With `kill < 1`
    the network grows by `1 - kill` nodes per step on average.

    The system has the groups `nodes` and `links`, the deletion `death`, and the duplication `birth`.

    Args:
        n_nodes:
            The number of nodes.

        kill:
            The probability that the drawn node leaves at a step.

        inherit:
            The probability that the offspring inherits a link of its parent.

        parent:
            The probability that the offspring joins its parent.

        new:
            The probability that the offspring joins a node its parent does not join.

        density:
            The link probability of the initial Erdős-Rényi graph.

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

    References:
        - Jensen 2023
        - Sole et al. 2002
    """

    _topics = ('network', 'duplication', 'deletion', 'evolution', 'protein interaction network', 'connectance')

    def __init__(
        self,
        *,
        n_nodes: int = 100,
        kill: float = 1.0,
        inherit: float = 0.5,
        parent: float = 0.5,
        new: float = 0.01,
        density: float = 0.05,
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
        self.n_nodes = n_nodes
        self.kill = kill
        self.inherit = inherit
        self.parent = parent
        self.new = new
        self.density = density

    def _get_duplicate(self, s: SimpleNamespace) -> dict[str, object]:
        """Return the copy of one node a step, keeping each link with `inherit` and joining each node with `new`."""
        change = {
            **copy_links(
                s.get_value('nodes', at='target'),
                s.get_value('nodes', at='created'),
                keep=self.inherit,
                parent=self.parent,
            ),
            edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
        }
        return {'probability': 1, 'change': change, 'weight': s.get_value('new'), 'fire': 'one', 'draw': 'each'}

    def _build_system(self) -> System:
        """Return the steady-state duplication-deletion network of Jensen."""
        graph = nx.gnp_random_graph(self.n_nodes, self.density, seed=check_random_state(self.random_state))
        death = Interaction(
            'death',
            constants={'kill': self.kill},
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'die': {
                            'probability': s.get_value('kill'),
                            'change': {node(s.get_value('nodes')): -1},
                            'fire': 'one',
                        },
                    },
                ),
            ],
        )
        birth = Interaction(
            'birth',
            roles={'target': 'nodes', 'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            constants={'new': self.new},
            laws=lambda s: [DynamicLaw(jumps={'duplicate': self._get_duplicate(s)})],
        )
        space = NetworkSpace(graph)
        nodes = DuplicatingNodeElement('nodes', space=space)
        edges = Element('links', space=space.get_cells('edges'))
        degree = Interaction(
            'degree',
            laws=lambda s: [DynamicLaw(target=s.get_value('nodes.degree'), update=neighbors(1))],
        )
        return System(
            self.label,
            components=[nodes, edges, death, birth, degree],
            space=space,
        )


SYSTEM = 'duplication_deletion'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    DuplicationDeletionSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(201) * 20.0)
)


def connectance(inherit, n_nodes=100, until=4000):
    """Return every 40th step and the connectance of the network then, the share of its pairs that are linked."""
    system = DuplicationDeletionSystem(n_nodes=n_nodes, inherit=inherit, random_state=0)
    run = system.prepare().simulate(horizon=until)
    steps = np.arange(0, until + 1, 40)
    links = np.array([len(run.get_network(int(step)).sources) for step in steps])
    return steps, links / (n_nodes * (n_nodes - 1) / 2)


# %%
# Steady connectance
# ------------------
# The connectance should relax to Eq. 8.84 of Jensen,
# `C = (new (N - 2) + parent) / (N - 1 + (new - inherit) (N - 2))`, from any starting network, at a level that rises
# with the fidelity `inherit` of the duplication.

fig, axis = plt.subplots(figsize=(6, 4))
for index, inherit in enumerate((0.3, 0.5, 0.7)):
    axis.plot(*connectance(inherit), color=f'C{index}', linewidth=0.8, label=f'inherit = {inherit}')
    axis.axhline((0.01 * 98 + 0.5) / (99 + (0.01 - inherit) * 98), color=f'C{index}', linestyle='--')
axis.set_xlabel('step')
axis.set_ylabel('connectance')
axis.set_title('Simulated connectance (lines) and Eq. 8.84 (dashed)')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the steady connectance follows Jensen's Eq. 8.84 at a
# fixed size, and no node dies without deletion.

check_system(DuplicationDeletionSystem(random_state=0))

# Check that the mean connectance of the steady state is Eq. 8.84 of Jensen and that the size stays fixed.
n_nodes, inherit, parent, new = 100, 0.5, 0.5, 0.01
system = DuplicationDeletionSystem(n_nodes=n_nodes, inherit=inherit, parent=parent, new=new, random_state=0)
trajectory = system.prepare().simulate(horizon=4000)
frames = range(2000, 4001, 10)
connectance = [len(trajectory.get_network(frame).sources) / (n_nodes * (n_nodes - 1) / 2) for frame in frames]
expected = (new * (n_nodes - 2) + parent) / (n_nodes - 1 + (new - inherit) * (n_nodes - 2))
assert {len(trajectory.get_network(frame).nodes) for frame in frames} == {n_nodes}
np.testing.assert_allclose(np.mean(connectance), expected, rtol=0.15, atol=0.0)

# Check that the deletion probability is a constant of the death, so no node leaves when it is set to 0.
built = DuplicationDeletionSystem(n_nodes=20, kill=0.5, random_state=0).prepare().system_
assert built.get_params()['death__kill'] == 0.5
trajectory = built.set_params(death__kill=0.0).prepare().simulate(horizon=10)
assert len(trajectory.get_network(-1).nodes) == 30
