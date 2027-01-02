"""
# Erdős-Rényi, Watts-Strogatz, and Newman-Watts graphs

An Erdős-Rényi graph is built one step of random edges at a time on 200 nodes. Isolated nodes and small trees merge
into one giant component, colored by degree, once the mean degree passes 1.
"""

# %%
# The graph starts empty and reaches mean degree 4 after 100 steps. The graph view places the nodes with its force
# layout and colors them by degree.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from scipy.stats import poisson

from shared.checks import check_system, expect_error
from shared.mathematics.networks import DEGREE_VISUAL
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, neighbors, where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

ENSEMBLES = ('erdos_renyi', 'watts_strogatz', 'newman_watts')


class EnsembleNodeElement(Element):
    """Node of a random graph, with its degree and its place on a ring.

    The linking of `RandomGraphEnsemblesSystem` holds the probability `rate` that a node adds an edge to a random node,
    once per step.

    Args:
        label:
            The label of the node group.

        degree:
            The number of edges of the node, read at the start of every step.

        position:
            The place of the node on the ring of a Watts-Strogatz or a Newman-Watts graph.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    _visual = DEGREE_VISUAL

    def __init__(
        self,
        label: str,
        *,
        degree: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        position: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.degree = degree
        self.position = position


class LatticeLinkElement(Element):
    """Link of a Watts-Strogatz or a Newman-Watts graph, with the places of the two nodes it joined on the ring.

    A link whose ends still sit at these places has not been rewired, and a link of a Newman-Watts graph marks whether
    it has added its shortcut.

    Args:
        label:
            The label of the link group.

        first:
            The place on the ring of the end of the link first in node order.

        second:
            The place on the ring of the other end of the link.

        added:
            Whether the link has added its shortcut, 1 or 0.

        space:
            The network whose links hold one member each, or `None` for one link.
    """

    def __init__(
        self,
        label: str,
        *,
        first: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        second: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        added: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.first = first
        self.second = second
        self.added = added


class RandomGraphEnsemblesSystem(BaseSystem):
    """The construction of an Erdős-Rényi, a Watts-Strogatz, or a Newman-Watts random graph.

    The graph is built one step of new edges at a time.

    The Erdős-Rényi graph starts empty and every node adds an edge to a random node with a probability that brings the
    mean degree to `mean_degree` after `steps` steps, so a giant component emerges when the mean degree passes 1. A node
    adds at most one edge per step, so the construction takes at least `mean_degree / 2` steps. With `directed` the
    Erdős-Rényi graph is directed and every node adds an out-edge to a random node, so `mean_degree` is the mean
    out-degree, equal to the mean in-degree, and the construction takes at least `mean_degree` steps. The Watts-Strogatz
    graph starts as a ring where every node `i` joins its `mean_degree` nearest nodes, and every edge from `i` to
    `i + j` not yet rewired keeps `i` and moves its other end to a random node at a rate that rewires a fraction
    `rewiring` of the edges after `steps` steps, as `nx.watts_strogatz_graph` does. Every edge is rewired at most once,
    so every node keeps at least `mean_degree / 2` edges, and paths shorten while the clustering stays high. The
    Newman-Watts graph starts from the same ring and keeps it. Every edge of the ring adds at most one shortcut from its
    lattice end `i` to a random node not yet joined to `i`, with a chance per step that adds a shortcut for a fraction
    `rewiring` of the ring edges after `steps` steps, as `nx.newman_watts_strogatz_graph` does, so the graph stays
    connected. The system has the groups `nodes` and `links`, the map `degree`, and the interaction `linking`,
    `rewiring`, or `shortcuts`.

    Args:
        n_nodes:
            The number of nodes.

        ensemble:
            `'erdos_renyi'`, `'watts_strogatz'`, or `'newman_watts'`.

        mean_degree:
            The mean degree of the Erdős-Rényi graph, or the even number of nearest neighbours every node joins on the
            ring of the Watts-Strogatz and Newman-Watts graphs.

        rewiring:
            The fraction of the edges of the ring rewired after `steps` steps for Watts-Strogatz, or the probability
            that an edge of the ring has added its shortcut after `steps` steps for Newman-Watts. The Erdős-Rényi
            ensemble does not read it.

        steps:
            The number of steps of the construction.

        directed:
            Whether the Erdős-Rényi graph is directed. Only the Erdős-Rényi ensemble takes it.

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
        ValidationError:
            The ensemble is unknown, an ensemble other than Erdős-Rényi is directed, or the Erdős-Rényi mean degree
            needs more than `steps` steps.

    References:
        - Erdős and Rényi 1959
        - Watts and Strogatz 1998
        - Newman and Watts 1999
        - Barabási 2016
    """

    _topics = ('network', 'random graph', 'small world', 'giant component')

    def __init__(
        self,
        *,
        n_nodes: int = 200,
        ensemble: str = 'erdos_renyi',
        mean_degree: float = 4.0,
        rewiring: float = 0.2,
        steps: int = 100,
        directed: bool = False,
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
        self.ensemble = ensemble
        self.mean_degree = mean_degree
        self.rewiring = rewiring
        self.steps = steps
        self.directed = directed

    @staticmethod
    def _get_degree() -> Interaction:
        """Return the update that sets the degree of every node from its edges."""
        return Interaction(
            'degree',
            laws=lambda s: [DynamicLaw(target=s.get_value('nodes.degree'), update=neighbors(1))],
        )

    @staticmethod
    def _get_variable_network(space: NetworkSpace) -> list[Element]:
        """Return the groups on the nodes and the edges of a network, which grow and shrink with it."""
        return [EnsembleNodeElement('nodes', space=space), Element('links', space=space.get_cells('edges'))]

    def _check_ensemble(self) -> None:
        """Raise an error for an unknown ensemble, a directed ensemble other than Erdős-Rényi, or too few steps.

        Raises:
            ValidationError:
                The ensemble is unknown, an ensemble other than Erdős-Rényi is directed, or the Erdős-Rényi mean degree
                needs more than `steps` steps.
        """
        if self.ensemble not in ENSEMBLES:
            error_msg = f'Unknown ensemble {self.ensemble!r}. Use one of {", ".join(ENSEMBLES)}.'
            raise ValidationError(error_msg)
        if self.directed and self.ensemble != 'erdos_renyi':
            error_msg = (
                f'The ensemble {self.ensemble!r} builds an undirected graph, so it takes no `directed`. Use '
                "`ensemble='erdos_renyi'` for a directed graph."
            )
            raise ValidationError(error_msg)
        if self.ensemble != 'erdos_renyi':
            return
        fewest = math.ceil(self.mean_degree if self.directed else self.mean_degree / 2)
        if self.steps < fewest:
            error_msg = (
                f'A node adds at most one edge per step, so a mean degree of {self.mean_degree!r} needs at least '
                f'{fewest} steps, not {self.steps!r}. Give `steps` of at least {fewest}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        self._check_ensemble()
        if self.ensemble == 'erdos_renyi':
            space = NetworkSpace(nx.empty_graph(self.n_nodes, create_using=nx.DiGraph if self.directed else nx.Graph))
            rate = self.mean_degree / self.steps if self.directed else self.mean_degree / 2 / self.steps
            groups = RandomGraphEnsemblesSystem._get_variable_network(space)
            linking = Interaction(
                'linking',
                space=space.get_cells('pairs'),
                constants={'rate': rate},
                laws=lambda s: [
                    DynamicLaw(
                        jumps={
                            'link': {
                                'probability': s.get_value('rate'),
                                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                            },
                        },
                    ),
                ],
            )
            return System(
                self.label,
                components=[*groups, RandomGraphEnsemblesSystem._get_degree(), linking],
                space=space,
            )
        ring = nx.watts_strogatz_graph(self.n_nodes, int(self.mean_degree), 0.0)
        space = NetworkSpace(ring)
        ends = np.sort(np.asarray(ring.edges(), dtype=float).reshape(-1, 2), axis=1)
        nodes = EnsembleNodeElement('nodes', position=np.arange(self.n_nodes, dtype=float), space=space)
        links = LatticeLinkElement('links', first=ends[:, 0], second=ends[:, 1], space=space.get_cells('edges'))
        rate = 1 - (1 - self.rewiring) ** (1 / self.steps)
        reach = int(self.mean_degree) // 2
        name, get_laws = (
            ('shortcuts', self._get_shortcuts) if self.ensemble == 'newman_watts' else ('rewiring', self._get_rewiring)
        )
        change = Interaction(name, space=CellSpace(kind='edges'), laws=lambda s: get_laws(s, rate, reach))
        return System(
            self.label,
            components=[nodes, links, RandomGraphEnsemblesSystem._get_degree(), change],
            space=space,
        )

    @staticmethod
    def _get_rewiring(s: SimpleNamespace, rate: float, reach: int) -> list[DynamicLaw]:
        """Return the rewiring of a link of the ring that has not been rewired yet.

        The link keeps its lattice end and moves the other one, as `nx.watts_strogatz_graph` does. The lattice end of
        the link from the place `i` to the place `i + j` is `i`, which comes last in node order when the link wraps
        around the ring. A rewired link has left the places it joined, so it is never rewired again.
        """
        source, target = s.get_value('nodes', at='source'), s.get_value('nodes', at='target')
        link, other = s.get_value('links', at='edge'), s.get_value('nodes', at='j')
        moved = (source.position - link.first) ** 2 + (target.position - link.second) ** 2
        chance = rate * where(moved < 1, 1, 0)
        wraps = where(link.second - link.first > reach, 1, 0)
        removed = {edge(source, target): -1}
        jumps = {
            'rewire': {'probability': chance * (1 - wraps), 'change': {**removed, edge(source, other): 1}},
            'rewire_wrapped': {'probability': chance * wraps, 'change': {**removed, edge(target, other): 1}},
        }
        return [DynamicLaw(jumps=jumps)]

    @staticmethod
    def _get_shortcuts(s: SimpleNamespace, rate: float, reach: int) -> list[DynamicLaw]:
        """Return the shortcut of a link of the ring that has not added one yet.

        The shortcut leaves the lattice end of the link for a random node, as `nx.newman_watts_strogatz_graph` does, and
        the jump marks the link `added` when it fires. The lattice end of the link from the place `i` to the place `i
        + j` is `i`, which comes last in node order when the link wraps around the ring. A shortcut starts marked, so it
        adds no shortcut of its own.
        """
        source, target = s.get_value('nodes', at='source'), s.get_value('nodes', at='target')
        link, other = s.get_value('links', at='edge'), s.get_value('nodes', at='j')
        chance = rate * (1 - link.added)
        wraps = where(link.second - link.first > reach, 1, 0)
        marked = {s.get_value('links.added', at='created'): 1, link.added: 1}
        jumps = {
            'shortcut': {'probability': chance * (1 - wraps), 'change': {edge(source, other): 1}, 'reset': marked},
            'shortcut_wrapped': {'probability': chance * wraps, 'change': {edge(target, other): 1}, 'reset': marked},
        }
        return [DynamicLaw(jumps=jumps)]


SYSTEM = 'random_graph_ensembles'

# The graph view lays out the nodes of a changing network by forces, which these settings keep compact and centred.
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/nodes/degree',
        name='degree',
        background=rrb.archetypes.GraphBackground(color=[40, 40, 40]),
        visual_bounds=rrb.VisualBounds2D(x_range=(-330, 330), y_range=(-330, 330)),
        force_link=rrb.archetypes.ForceLink(distance=40.0),
        force_many_body=rrb.archetypes.ForceManyBody(strength=-60.0),
        force_position=rrb.archetypes.ForcePosition(strength=0.05),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = RandomGraphEnsemblesSystem(random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# Giant component and small worlds
# --------------------------------
# The giant component of the Erdős-Rényi graph should follow `S = 1 - exp(-c S)` in the mean degree `c`, zero below 1.
# For the Watts-Strogatz construction, the mean path length should drop with the rewired share long before the
# clustering does, the small-world regime.

degrees, giants = [], []
for frame in range(len(trajectory.times)):
    graph = trajectory.get_network(frame).get_graph()
    degrees.append(2 * graph.number_of_edges() / 200)
    giants.append(max(len(component) for component in nx.connected_components(graph)) / 200)
mean = np.linspace(0.01, 4, 200)
theory = np.zeros_like(mean)
for _ in range(200):
    theory = 1 - np.exp(-mean * np.maximum(theory, 1e-3))
theory[mean < 1] = 0
shares = np.logspace(-3, 0, 8)
ring = nx.watts_strogatz_graph(300, 6, 0.0)
paths, clustering = [], []
for share in shares:
    system = RandomGraphEnsemblesSystem(n_nodes=300, ensemble='watts_strogatz', mean_degree=6, rewiring=share, steps=20)
    graph = system.prepare().simulate(horizon=20).get_network(-1).get_graph()
    graph = graph.subgraph(max(nx.connected_components(graph), key=len))
    paths.append(nx.average_shortest_path_length(graph) / nx.average_shortest_path_length(ring))
    clustering.append(nx.average_clustering(graph) / nx.average_clustering(ring))
fig, (giant, small) = plt.subplots(1, 2, figsize=(11, 4))
giant.plot(degrees, giants, 'o', markersize=3, label='construction')
giant.plot(mean, theory, 'k--', label=r'$S = 1 - e^{-cS}$')
giant.set_xlabel('mean degree c')
giant.set_ylabel('giant component share S')
giant.set_title('Erdős-Rényi giant component')
giant.legend()
small.semilogx(shares, paths, 'o-', label='L(p) / L(0)')
small.semilogx(shares, clustering, 's-', label='C(p) / C(0)')
small.set_xlabel('rewired share p')
small.set_title('Watts-Strogatz small world')
small.legend()
fig.tight_layout()
plt.show()

# %%
# Newman-Watts shortcuts
# ----------------------
# The Newman-Watts graph keeps the ring and lets every ring edge add at most one shortcut from its lattice end, with
# probability `rewiring` after `steps` steps. No edge is removed, so the graph stays connected, and the number of
# shortcuts should match `nx.newman_watts_strogatz_graph`, about `rewiring` times the number of ring edges.

probabilities = np.logspace(-2, 0, 6)
shortcuts, references = [], []
for probability in probabilities:
    system = RandomGraphEnsemblesSystem(
        n_nodes=300,
        ensemble='newman_watts',
        mean_degree=6,
        rewiring=probability,
        steps=20,
        random_state=0,
    )
    graph = system.prepare().simulate(horizon=20).get_network(-1).get_graph()
    shortcuts.append(graph.number_of_edges() - ring.number_of_edges())
    references.append(
        nx.newman_watts_strogatz_graph(300, 6, probability, seed=0).number_of_edges() - ring.number_of_edges(),
    )
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(probabilities, shortcuts, 'o', label='construction')
ax.loglog(probabilities, references, 's', label='NetworkX')
ax.loglog(probabilities, probabilities * ring.number_of_edges(), 'k--', label='p times ring edges')
ax.set_xlabel('shortcut probability p')
ax.set_ylabel('shortcuts')
ax.set_title('Newman-Watts shortcuts')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Directed graphs
# ---------------
# With `directed=True` every node adds out-edges to random nodes, so the mean out-degree and the mean in-degree both
# reach `mean_degree`. Both degrees of a node should follow the Poisson law of mean 4 in a large sparse graph.

directed = RandomGraphEnsemblesSystem(n_nodes=1000, directed=True, mean_degree=4.0, steps=20, random_state=0).prepare()
network = directed.simulate(horizon=20).get_network(-1)
out_degrees = np.bincount(network.sources, minlength=1000)
in_degrees = np.bincount(network.targets, minlength=1000)
k = np.arange(13)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(k, np.bincount(out_degrees, minlength=13)[:13] / 1000, 'o', label='out-degree')
ax.plot(k, np.bincount(in_degrees, minlength=13)[:13] / 1000, 's', label='in-degree')
ax.plot(k, poisson.pmf(k, 4.0), 'k--', label='Poisson, mean 4')
ax.set_xlabel('degree k')
ax.set_ylabel('share of nodes')
ax.set_title('Directed Erdős-Rényi degrees')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Erdős-Rényi, Watts-Strogatz, and Newman-Watts
# constructions match their ensembles and check their settings.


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


def _final_graph(system, until, seed=0):
    """Return the graph of the last frame of a run of a network whose topology changes."""
    trajectory = _run(system, until, dt=max(1, until // 10), random_state=seed)
    return trajectory.get_network(-1).get_graph(), trajectory


def _giant(graph):
    """Return the share of the nodes of a graph in its largest component."""
    if not graph.number_of_nodes():
        return 0.0
    return max(len(component) for component in nx.connected_components(graph)) / graph.number_of_nodes()


check_system(RandomGraphEnsemblesSystem(random_state=0))

# Check that the edge by edge Erdős-Rényi construction reaches its mean degree and a giant component after 1.
system = RandomGraphEnsemblesSystem(n_nodes=400, ensemble='erdos_renyi', mean_degree=4, steps=40)
trajectory = _run(system, 40, dt=1.0, random_state=1)
means = np.array([2 * len(trajectory.get_network(frame).sources) / 400 for frame in range(41)])
giants = np.array([_giant(trajectory.get_network(frame).get_graph()) for frame in range(41)])
np.testing.assert_allclose(means[-1], 4, rtol=0.1, atol=0.0)
assert giants[np.argmin(np.abs(means - 0.5))] < 0.1
assert giants[-1] > 0.9

# Check that rewiring a fifth of a ring shortens its paths far more than it lowers its clustering.
ring = nx.watts_strogatz_graph(300, 6, 0.0)
rewired, _ = _final_graph(
    RandomGraphEnsemblesSystem(n_nodes=300, ensemble='watts_strogatz', mean_degree=6, steps=50),
    50,
)
assert rewired.number_of_edges() == ring.number_of_edges()
paths = nx.average_shortest_path_length(rewired) / nx.average_shortest_path_length(ring)
clustering = nx.average_clustering(rewired) / nx.average_clustering(ring)
assert paths < 0.3
assert clustering > 0.4

# Check that rewiring every edge of a ring once, by its lattice end, gives the degrees of NetworkX.
for steps in [1, 10]:
    system = RandomGraphEnsemblesSystem(
        n_nodes=2000,
        ensemble='watts_strogatz',
        mean_degree=10,
        rewiring=1.0,
        steps=steps,
    )
    graph, _ = _final_graph(system, steps, seed=1)
    degrees = np.array([degree for _, degree in graph.degree])
    references = [nx.watts_strogatz_graph(2000, 10, 1.0, seed=seed) for seed in range(5)]
    reference = np.mean([np.var([degree for _, degree in ring.degree]) for ring in references])
    assert degrees.min() >= 5
    np.testing.assert_allclose(degrees.var(), reference, rtol=0.2, atol=0.0)

# Check that a partial rewiring over several steps moves about the requested share of the ring edges.
system = RandomGraphEnsemblesSystem(n_nodes=500, ensemble='watts_strogatz', mean_degree=10, rewiring=0.3, steps=10)
graph, _ = _final_graph(system, 10, seed=2)
ring = nx.watts_strogatz_graph(500, 10, 0.0)
kept = sum(ring.has_edge(*edge) for edge in graph.edges)
np.testing.assert_allclose(1 - kept / graph.number_of_edges(), 0.3, rtol=0.0, atol=0.03)

# Check that Newman-Watts keeps every ring edge and adds about `rewiring` shortcuts per ring edge, as NetworkX.
system = RandomGraphEnsemblesSystem(n_nodes=1000, ensemble='newman_watts', mean_degree=4, rewiring=0.2, steps=10)
graph, _ = _final_graph(system, 10, seed=0)
ring = nx.watts_strogatz_graph(1000, 4, 0.0)
references = [nx.newman_watts_strogatz_graph(1000, 4, 0.2, seed=seed) for seed in range(5)]
reference = np.mean([reference.number_of_edges() - 2000 for reference in references])
assert all(graph.has_edge(*edge) for edge in ring.edges)
np.testing.assert_allclose(graph.number_of_edges() - 2000, 0.2 * 2000, rtol=0.1, atol=0.0)
np.testing.assert_allclose(graph.number_of_edges() - 2000, reference, rtol=0.1, atol=0.0)

# Check that a ring edge sure to fire at every step adds one shortcut only, since it is marked once it fired.
system = RandomGraphEnsemblesSystem(
    n_nodes=200,
    ensemble='newman_watts',
    mean_degree=4,
    rewiring=1.0,
    steps=1,
    random_state=3,
)
trajectory = system.prepare().simulate(horizon=5)
graph = trajectory.get_network(-1).get_graph()
added = np.asarray(trajectory.get_values('links.added')[-1])
assert 390 <= graph.number_of_edges() - 400 <= 400
assert np.all(added[~np.isnan(added)] == 1)

# Check that the Erdős-Rényi construction reaches its mean degree, and refuses steps too few to reach it.
graph, _ = _final_graph(RandomGraphEnsemblesSystem(n_nodes=1000, mean_degree=10.0, steps=100), 100, seed=1)
np.testing.assert_allclose(2 * graph.number_of_edges() / graph.number_of_nodes(), 10, rtol=0.05, atol=0.0)
with expect_error(ValidationError, 'at least 5 steps'):
    RandomGraphEnsemblesSystem(n_nodes=1000, mean_degree=10.0, steps=1).prepare()

# Check that the directed Erdős-Rényi graph reaches the mean out-degree and in-degree `mean_degree`.
system = RandomGraphEnsemblesSystem(n_nodes=500, directed=True, mean_degree=4.0, steps=20, random_state=0).prepare()
network = system.simulate(horizon=20).get_network(-1)
links = set(zip(network.sources.tolist(), network.targets.tolist(), strict=True))
assert system.system_.space.graph.is_directed()
assert any((target, source) in links for source, target in links)
np.testing.assert_allclose(np.bincount(network.sources, minlength=500).mean(), 4, rtol=0.1, atol=0.0)
np.testing.assert_allclose(np.bincount(network.targets, minlength=500).mean(), 4, rtol=0.1, atol=0.0)

# Check that a node adding one out-edge per step needs at least `mean_degree` steps.
with expect_error(ValidationError, 'at least 4 steps'):
    RandomGraphEnsemblesSystem(n_nodes=100, directed=True, mean_degree=4.0, steps=3).prepare()

# Check that only the Erdős-Rényi ensemble takes `directed`.
with expect_error(ValidationError, r"'watts_strogatz'.*`directed`"):
    RandomGraphEnsemblesSystem(ensemble='watts_strogatz', directed=True).prepare()

# Check that an unknown ensemble raises an error that lists the ensembles.
with expect_error(ValidationError, 'watts_strogatz'):
    RandomGraphEnsemblesSystem(ensemble='lattice').prepare()

# Check that the probability of a new edge per step is a constant of the linking, set by nested name.
built = RandomGraphEnsemblesSystem(n_nodes=20, mean_degree=4.0, steps=10, random_state=0).prepare().system_
np.testing.assert_allclose(built.get_params()['linking__rate'], 0.2, rtol=1e-06, atol=1e-12)
assert 'nodes__rate' not in built.get_params()
empty = built.set_params(linking__rate=0.0).prepare().simulate(horizon=10)
assert len(empty.get_network(-1).edges) == 0
