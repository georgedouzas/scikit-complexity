"""
# PageRank

Iterating the random surfer's update from uniform ranks on Zachary's karate club concentrates the rank on the two
hubs, the instructor and the administrator, within a few steps, and converges geometrically to the PageRank of the
graph, at a rate set by the damping factor.
"""

# %%
# The ranks start uniform and are updated 40 times with the damping `d = 0.85`. The system logs the ranks as time
# series. After the run the ranks at every step are logged again as the sizes of the nodes of the graph, and the
# blueprint puts this graph first, as the primary view.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.mathematics.networks import NodeRankElement, PagerankInteraction
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class PagerankSystem(BaseSystem):
    """The PageRank iteration `r_i' = (1 - d) / n + d Σ_j A_ij r_j / k_j`.

    The network is undirected.

    The ranks start uniform, stay normalized, and converge to the PageRank of the graph. Every node needs a link. The
    system has the ranks `pages.rank`.

    Args:
        graph:
            The undirected NetworkX graph without isolated nodes, or `None` for Zachary's karate club.

        damping:
            The probability `d` that the surfer follows a link rather than jumping to a random node.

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
        - Brin and Page 1998
        - Thurner et al. 2018
        - Jensen 2023
    """

    _topics = ('network', 'pagerank', 'centrality', 'discrete map')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        damping: float = 0.85,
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
        self.graph = graph
        self.damping = damping

    def _build_system(self) -> System:
        """Return the system of the pages with uniform ranks and their iteration."""
        graph = nx.karate_club_graph() if self.graph is None else self.graph
        size = graph.number_of_nodes()
        degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
        pages = NodeRankElement('pages', rank=np.full(size, 1 / size), degree=degrees, space=NetworkSpace(graph))
        return System(
            self.label,
            elements=[pages],
            interactions=[PagerankInteraction('links', target='pages', damping=self.damping, n_nodes=size)],
        )


SYSTEM = 'pagerank'

graph = nx.karate_club_graph()
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.GraphView(origin='/club', name='rank of every node'),
        rrb.TimeSeriesView(origin='/pages', name='ranks'),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = PagerankSystem(graph=graph).prepare().simulate(observers=[observer], horizon=40)
ranks = trajectory.get_values('pages.rank')
layout = nx.spring_layout(graph, seed=1)
positions = np.array([layout[node] for node in graph.nodes]) * 300
observer.recording_.log('club', rr.GraphEdges(list(graph.edges), graph_type='undirected'), static=True)
for time, row in zip(trajectory.times, ranks, strict=True):
    observer.recording_.set_time('sim_time', duration=time)
    shades = plt.get_cmap('plasma')(row / ranks.max())[:, :3]
    observer.recording_.log(
        'club',
        rr.GraphNodes(list(graph.nodes), positions=positions, colors=shades, radii=200 * row, show_labels=False),
    )
observer.recording_.flush()

# %%
# Convergence to PageRank
# -----------------------
# The ranks should stay normalized and converge to NetworkX's PageRank of the unweighted graph, with the error falling
# by the factor `d = 0.85` per step at worst, and the final ranks should grow with the degree of the nodes.

exact = nx.pagerank(graph, alpha=0.85, weight=None, tol=1e-12)
exact = np.array([exact[node] for node in graph.nodes])
error = np.abs(ranks - exact).sum(axis=1)
fig, (convergence, by_degree) = plt.subplots(1, 2, figsize=(11, 4))
convergence.semilogy(trajectory.times, error, 'o-', markersize=3, label='simulated')
convergence.semilogy(trajectory.times, error[0] * 0.85**trajectory.times, 'k--', label='$0.85^t$')
convergence.set_xlabel('step')
convergence.set_ylabel('L1 distance to PageRank')
convergence.set_title(f'Geometric convergence; total rank {ranks[-1].sum():.6f}')
convergence.legend()
degree = np.array([graph.degree(node) for node in graph.nodes])
by_degree.plot(degree, ranks[-1], 'o', label='simulated')
by_degree.plot(degree, exact, 'k.', markersize=4, label='networkx.pagerank')
by_degree.set_xlabel('degree')
by_degree.set_ylabel('rank')
by_degree.set_title('Hubs collect the rank')
by_degree.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the PageRank iteration converges to the PageRank of
# NetworkX.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(PagerankSystem(graph=nx.karate_club_graph()))

# Check that the PageRank iteration converges to the PageRank computed by NetworkX.
graph = nx.les_miserables_graph()
ranks = _run(PagerankSystem(graph=graph, damping=0.85), 200).get_values('pages.rank')[-1]
expected = nx.pagerank(graph, alpha=0.85, weight=None, tol=1e-14, max_iter=1000)
np.testing.assert_allclose(ranks, [expected[node] for node in graph.nodes], atol=1e-8)
