"""
# Random failures and targeted attacks

A scale-free network loses its nodes of the largest degree, one degree class per step. The hubs hold the network
together, so once a sixth of the nodes are gone it falls apart into small pieces, while random failures of as
many nodes leave its giant component almost whole. Removed once, at random, the nodes of any network are a site
percolation, whose giant component vanishes below a threshold of the share of the nodes kept.
"""

# %%
# The targeted attack runs on a Barabási-Albert graph of 300 nodes with two edges per node. The graph view places the
# nodes present with its force layout and colors them by degree.

import math
import re
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.mathematics.networks import DEGREE_VISUAL
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import neighbors, node, reduction, where
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, PerMember, Role, check_random_state

STRATEGIES = ('random', 'targeted')


REMOVALS: dict[str, dict[str, object]] = {'gradual': {'rate': 0.01}, 'once': {}}


REMOVAL_KEYS = {'gradual': ('rate',), 'once': ('keep',)}


MATRIX_DIMENSIONS = 2


class FailingElement(Element):
    """Nodes of a network under failures or attacks, each with its degree `degree`.

    Args:
        label:
            The label of the nodes.

        degree:
            The initial number of edges of every node, one per node or shared.

        space:
            The network with one node per site, or `None` for one node.
    """

    _visual = DEGREE_VISUAL

    def __init__(
        self,
        label: str,
        *,
        degree: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.degree = degree


class AttackInteraction(Interaction):
    """Removal of the nodes of a network by random failures or by an attack on the nodes of the largest degree.

    The degree of every node is read from the edges at the start of every step. Under the gradual removal every node
    fails with the probability `rate` per step under random failures, and under a targeted attack the nodes of the
    largest degree are removed, one degree class per step. Under the removal once every node is removed in the first
    step with the probability `1 - keep`, and no node is removed later.

    Args:
        label:
            The label of the interaction.

        target:
            The nodes whose degrees the interaction sets and that fail.

        strategy:
            `'random'` for random failures or `'targeted'` for attacks on the largest degree, read by the gradual
            removal.

        removal:
            `'gradual'` for removals at every step or `'once'` for one removal in the first step.

        rate:
            The probability that a node fails in a step under random failures and the gradual removal.

        keep:
            The probability that a node is kept under the removal once, one per node or shared.

    Raises:
        ValidationError:
            The strategy or the removal is unknown.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'nodes',
        strategy: str = 'targeted',
        removal: str = 'gradual',
        rate: float = 0.01,
        keep: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed(0, 1)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.strategy = strategy
        self.removal = removal
        self.rate = rate
        self.keep = keep

    def _check(self) -> None:
        """Raise an error for an unknown strategy or removal.

        Raises:
            ValidationError:
                The strategy or the removal is unknown.
        """
        super()._check()
        self._check_variant('strategy', self.strategy, STRATEGIES)
        self._check_variant('removal', self.removal, tuple(REMOVALS))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the degrees and the removals as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        degree = neighbors(1)
        if self.removal == 'once':
            removal = where(context.t <= 0, 1 - context.keep, 0)
        elif self.strategy == 'targeted':
            removal = where(degree - reduction(degree, kind='max') >= 0, 1, 0)
        else:
            removal = context.rate
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context.target.degree, update=degree),
            DynamicLaw(jumps={'remove': {'probability': removal, 'change': {node(context.target): -1}}}),
        ]


class NetworkAttackSystem(BaseSystem):
    """Failures or attacks on a network, by default a scale-free one.

    A scale-free network is robust to random failures but fragile to attacks on hubs.

    The network is the given graph, or a Barabási-Albert graph. Under the gradual removal, random failures remove every
    node with the probability `rate` per step, and the giant component of a scale-free network shrinks slowly, while a
    targeted attack removes the nodes of the largest degree every step, and the giant component breaks up after a few
    percent of the nodes are gone. Under the removal once, every node is kept with the probability `keep` and the others
    are removed in the first step, which is site percolation, or a targeted attack removes the share `1 - keep` of the
    nodes of the largest degree in the first step. The network of every later frame is the kept subgraph. The system has
    the groups `nodes` and `links`.

    Args:
        graph:
            The undirected NetworkX graph or the symmetric adjacency matrix, or `None` for the Barabási-Albert graph of
            `n_nodes` and `edges`. Its nodes are numbered in its order, the given graph is not changed, and `clone`
            copies it.

        n_nodes:
            The number of nodes of the Barabási-Albert graph.

        edges:
            The number of edges every node of the Barabási-Albert graph joins with.

        strategy:
            `'random'` for random failures or `'targeted'` for attacks on the largest degree.

        removal:
            `'gradual'` for removals at every step or `'once'` for one removal in the first step.

        removal_params:
            The settings of the removal, or `None` for its defaults. The gradual removal takes `rate`, the probability
            that a node fails in a step under random failures, `0.01` by default, and no setting under a targeted
            attack. The removal once takes `keep`, required: the probability that a node is kept, a float, a dict of
            the probability by the initial degree, or a function of the initial degree, and a float only under a
            targeted attack, for the share of the nodes kept. A dict can be pickled for parallel runs, and a lambda
            cannot.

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
            The graph is directed or the matrix is not square and symmetric, the strategy or the removal is unknown,
            `removal_params` is no dict, holds a setting the removal does not take, lacks `keep` under the removal
            once, or holds `rate` under a targeted attack, or `keep` is no probability, is no float under a targeted
            attack, or lacks a degree of the graph.

    References:
        - Albert, Jeong, and Barabási 2000
        - Cohen et al. 2000
        - Callaway et al. 2000
        - Ramasco 2020
    """

    _topics = ('network', 'robustness', 'percolation', 'attack', 'scale-free')

    def __init__(
        self,
        *,
        graph: nx.Graph | npt.ArrayLike | None = None,
        n_nodes: int = 300,
        edges: int = 2,
        strategy: str = 'targeted',
        removal: str = 'gradual',
        removal_params: Mapping[str, object] | None = None,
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
        self.n_nodes = n_nodes
        self.edges = edges
        self.strategy = strategy
        self.removal = removal
        self.removal_params = removal_params

    def _check(self) -> None:
        """Raise an error for a graph, a strategy, a removal, or settings of the removal the system cannot take.

        Raises:
            ValidationError:
                The graph is directed or the matrix is not square and symmetric, the strategy or the removal is
                unknown, or the settings of the removal are invalid, named in the message.
        """
        super()._check()
        self._check_graph()
        owner = f'the system {self.label!r}'
        if self.strategy not in STRATEGIES:
            error_msg = f'Unknown strategy {self.strategy!r} of {owner}. Use one of {", ".join(map(repr, STRATEGIES))}.'
            raise ValidationError(error_msg)
        if self.removal not in REMOVALS:
            error_msg = f'Unknown removal {self.removal!r} of {owner}. Use one of {", ".join(map(repr, REMOVALS))}.'
            raise ValidationError(error_msg)
        params = {} if self.removal_params is None else self.removal_params
        if not isinstance(params, Mapping):
            error_msg = f'The removal_params of {owner} are {params!r}. Give a dict of the settings of the removal.'
            raise ValidationError(error_msg)
        keys = REMOVAL_KEYS[self.removal]
        for key in params:
            if key not in keys:
                error_msg = (
                    f'Unknown key {key!r} in the removal_params of {owner}. The removal {self.removal!r} takes '
                    f'{", ".join(map(repr, keys))}.'
                )
                raise ValidationError(error_msg)
        if self.removal == 'gradual' and self.strategy == 'targeted' and 'rate' in params:
            error_msg = (
                f'The removal_params of {owner} hold a rate, which the strategy {self.strategy!r} does not read. Drop '
                "it or use strategy='random'."
            )
            raise ValidationError(error_msg)
        if self.removal == 'once':
            self._check_keep(params, owner)

    def _check_graph(self) -> None:
        """Raise an error for a directed graph or a matrix that is not square and symmetric."""
        if self.graph is None:
            return
        if isinstance(self.graph, nx.Graph):
            if self.graph.is_directed():
                error_msg = f'The graph of the system {self.label!r} is directed. Give an undirected graph.'
                raise ValidationError(error_msg)
            return
        matrix = np.asarray(self.graph)
        square = matrix.ndim == MATRIX_DIMENSIONS and matrix.shape[0] == matrix.shape[1]
        if not square or not np.array_equal(matrix, matrix.T):
            error_msg = (
                f'The graph of the system {self.label!r} is a matrix of the shape {matrix.shape} that is not square '
                'and symmetric. Give an undirected NetworkX graph or a symmetric adjacency matrix.'
            )
            raise ValidationError(error_msg)

    def _check_keep(self, params: Mapping[str, object], owner: str) -> None:
        """Raise an error for a missing kept probability, or one that is no probability or does not fit the strategy."""
        if 'keep' not in params:
            error_msg = (
                f"The removal_params of {owner} lack 'keep', the probability that a node is kept, for the removal "
                "'once'."
            )
            raise ValidationError(error_msg)
        keep = params['keep']
        degree_dependent = isinstance(keep, Mapping) or callable(keep)
        if self.strategy == 'targeted' and degree_dependent:
            error_msg = (
                f'The keep in the removal_params of {owner} is a dict or a function of the degree, which the strategy '
                "'targeted' does not take. Give the share of the nodes kept as a float."
            )
            raise ValidationError(error_msg)
        if isinstance(keep, Mapping):
            for degree, probability in keep.items():
                self._check_probability(probability, f'The keep of the degree {degree!r} of {owner}')
        elif not callable(keep):
            self._check_probability(keep, f'The keep of {owner}')

    @staticmethod
    def _check_probability(value: object, name: str) -> None:
        """Raise an error for a value that is no number in `[0, 1]`."""
        number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
        if not number or not 0 <= cast(float, value) <= 1:
            error_msg = f'{name} is {value!r}. Give a probability in [0, 1].'
            raise ValidationError(error_msg)

    def _get_graph(self) -> nx.Graph:
        """Return the graph with its nodes numbered in its order, the Barabási-Albert graph by default."""
        if self.graph is None:
            return nx.barabasi_albert_graph(self.n_nodes, self.edges, seed=self.random_state)
        graph = self.graph if isinstance(self.graph, nx.Graph) else nx.from_numpy_array(np.asarray(self.graph))
        return nx.convert_node_labels_to_integers(graph)

    def _get_keep(self, graph: nx.Graph) -> npt.NDArray[np.float64]:
        """Return the probability that every node is kept, from its initial degree."""
        keep = cast(Mapping[str, object], self.removal_params)['keep']
        degrees = np.asarray([degree for _, degree in graph.degree()], dtype=int)
        if self.strategy == 'targeted':
            share = float(cast(float, keep))
            order = np.lexsort((check_random_state(self.random_state).permutation(degrees.size), -degrees))
            kept = np.ones(degrees.size)
            kept[order[: round((1 - share) * degrees.size)]] = 0.0
            return kept
        if isinstance(keep, Mapping):
            missing = sorted(set(degrees.tolist()) - set(keep))
            if missing:
                error_msg = (
                    f'The keep of the system {self.label!r} lacks the degrees {missing} of the graph. Give the '
                    'probability that a node is kept for every degree.'
                )
                raise ValidationError(error_msg)
            return np.asarray([float(cast(float, keep[degree])) for degree in degrees.tolist()])
        if callable(keep):
            kept = np.asarray([float(keep(degree)) for degree in degrees.tolist()])
            for degree, probability in zip(degrees.tolist(), kept.tolist(), strict=True):
                self._check_probability(probability, f'The keep of the degree {degree} of the system {self.label!r}')
            return kept
        return np.full(degrees.size, float(cast(float, keep)))

    def _build_system(self) -> System:
        """Return the system of the network and the removal of its nodes.

        Returns:
            system:
                The system of the network and the removal of its nodes.

        Raises:
            ValidationError:
                The kept probabilities lack a degree of the graph, or one that a function gives is no probability.
        """
        graph = self._get_graph()
        params = {} if self.removal_params is None else dict(self.removal_params)
        if self.removal == 'once':
            keep = self._get_keep(graph)
            removal = AttackInteraction('removal', target='nodes', strategy=self.strategy, removal='once', keep=keep)
        else:
            rate = cast(float, params.get('rate', REMOVALS['gradual']['rate']))
            removal = AttackInteraction('removal', target='nodes', strategy=self.strategy, rate=rate)
        nodes = FailingElement('nodes', space=NetworkSpace(graph))
        return System(self.label, elements=[nodes], interactions=[removal])


SYSTEM = 'network_attack'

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
trajectory = NetworkAttackSystem(random_state=0).prepare().simulate(observers=[observer], horizon=17)


def giant_share(trajectory, frame, size):
    """Return the share of the original nodes in the largest component at a frame."""
    graph = trajectory.get_network(frame).get_graph()
    return max((len(component) for component in nx.connected_components(graph)), default=0) / size


# %%
# Giant component against removed nodes
# -------------------------------------
# Under a targeted attack the giant component should collapse once the hubs are gone, near a removed share of 0.1,
# while random failures should shrink it only by the nodes they remove, as for a network with no percolation threshold.

size = 1000
fig, axis = plt.subplots(figsize=(6, 4))
for strategy, params in (('targeted', None), ('random', {'rate': 0.01})):
    system = NetworkAttackSystem(n_nodes=size, strategy=strategy, removal_params=params, random_state=0)
    run = system.prepare().simulate(horizon=60)
    removed = [1 - len(run.get_network(frame).nodes) / size for frame in range(len(run.times))]
    giants = [giant_share(run, frame, size) for frame in range(len(run.times))]
    axis.plot(removed, giants, 'o-', markersize=3, label=strategy)
axis.plot([0, 1], [1, 0], 'k:', label='removed nodes only')
axis.set_xlim(0, 0.5)
axis.set_xlabel('share of nodes removed')
axis.set_ylabel('share of nodes in the giant component')
axis.set_title('Scale-free networks are robust to failures and fragile to attacks')
axis.legend()
fig.tight_layout()
plt.show()

# %%
# Site percolation on a given graph
# ---------------------------------
# The removal once keeps every node of an Erdős-Rényi graph of 2000 nodes and mean degree 4 with the probability `b`
# and removes the others in the first step. The giant component of the kept graph should vanish below the threshold
# `b_c = <k> / <k(k - 1)>` of the degrees `k` of the graph, near 0.25, and grow past it.

graph = nx.gnp_random_graph(2000, 0.002, seed=1)
degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
threshold = degrees.mean() / (degrees * (degrees - 1)).mean()
kept = np.linspace(0.05, 1.0, 12)
shares = []
for share in kept:
    params = {'keep': share}
    system = NetworkAttackSystem(graph=graph, strategy='random', removal='once', removal_params=params, random_state=0)
    shares.append(giant_share(system.prepare().simulate(horizon=1), 1, graph.number_of_nodes()))
fig, axis = plt.subplots(figsize=(6, 4))
axis.plot(kept, shares, 'o-', markersize=3, label='largest component')
axis.axvline(threshold, color='k', linestyle=':', label='threshold <k>/<k(k-1)>')
axis.set_xlabel('probability b that a node is kept')
axis.set_ylabel('share of all nodes in the largest component')
axis.set_title('A giant component appears past the site percolation threshold')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and targeted attacks break the giant component faster than
# failures, the removal settings are checked, and site removal keeps its share.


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


def _sizes(system, until=30):
    """Return the number of nodes present at every third frame of a run of an attack."""
    trajectory = system.prepare().simulate(horizon=until)
    return [len(trajectory.get_network(frame).nodes) for frame in range(0, until + 1, 3)]


def _once(graph, keep, strategy='random', random_state=0, until=3):
    """Return the trajectory of a removal once on a graph with the kept probability `keep`."""
    params = {'keep': keep}
    system = NetworkAttackSystem(graph=graph, strategy=strategy, removal='once', removal_params=params, random_state=0)
    return system.set_params(random_state=random_state).prepare().simulate(horizon=until)


check_system(NetworkAttackSystem(random_state=0))

# Check that removing hubs destroys the giant component while as many random failures leave it mostly whole.
trajectory = (
    NetworkAttackSystem(n_nodes=500, strategy='targeted', random_state=0).prepare().simulate(horizon=np.arange(25.0))
)
frame = next(frame for frame in range(25) if len(trajectory.get_network(frame).nodes) <= 425)
attacked = trajectory.get_network(frame).get_graph()
removed = 500 - attacked.number_of_nodes()
rate = removed / 500 / frame
failures = NetworkAttackSystem(n_nodes=500, strategy='random', removal_params={'rate': rate}, random_state=0)
failed, _ = _final_graph(failures, frame)
assert _giant(attacked) < 0.5
assert _giant(failed) > 0.9
assert len(trajectory.get_network(0).nodes) == 500

# Check that an unknown strategy raises an error that lists the strategies.
with expect_error(ValidationError, 'targeted'):
    NetworkAttackSystem(strategy='flood', random_state=0).prepare()

# Check that the network of frame 0 is the given graph, and that the run leaves the given graph whole.
graph = nx.gnp_random_graph(2000, 0.002, seed=1)
trajectory = NetworkAttackSystem(graph=graph, strategy='random', random_state=0).prepare().simulate(horizon=2)
first = trajectory.get_network(0).get_graph()
assert sorted(first.nodes) == sorted(graph.nodes)
assert {tuple(sorted(edge)) for edge in first.edges} == {tuple(sorted(edge)) for edge in graph.edges}
assert graph.number_of_nodes() == 2000
assert len(trajectory.get_network(2).nodes) < 2000

# Check that a symmetric adjacency matrix gives the network of frame 0.
system = NetworkAttackSystem(graph=nx.to_numpy_array(nx.path_graph(5)), strategy='random', random_state=0)
first = system.prepare().simulate(horizon=1).get_network(0).get_graph()
assert nx.is_isomorphic(first, nx.path_graph(5))
assert sorted(tuple(sorted(edge)) for edge in first.edges) == [(0, 1), (1, 2), (2, 3), (3, 4)]

# Check that the default network is the Barabási-Albert graph of `n_nodes` and `edges`.
first = NetworkAttackSystem(n_nodes=60, edges=3, random_state=4).prepare().simulate(horizon=1).get_network(0)
expected = nx.barabasi_albert_graph(60, 3, seed=4)
assert {tuple(sorted(edge)) for edge in first.get_graph().edges} == {tuple(sorted(e)) for e in expected.edges}

# Check that a directed graph or a matrix that is not square and symmetric raises an error naming the graph.
for graph in [nx.gnp_random_graph(10, 0.3, seed=0, directed=True), np.ones((3, 4)), np.triu(np.ones((4, 4)), 1)]:
    with expect_error(ValidationError, 'graph'):
        NetworkAttackSystem(graph=graph, random_state=0).prepare()

# Check that the default removal and a rate in `removal_params` give the node counts of the former `rate`.
assert _sizes(NetworkAttackSystem(n_nodes=200, random_state=3)) == [200, 196, 191, 182, 175, 127, 0, 0, 0, 0, 0]
random = NetworkAttackSystem(n_nodes=200, strategy='random', random_state=3)
assert _sizes(random) == [200, 194, 191, 187, 184, 177, 173, 167, 163, 158, 154]
faster = NetworkAttackSystem(n_nodes=200, strategy='random', removal_params={'rate': 0.02}, random_state=3)
assert _sizes(faster) == [200, 190, 182, 174, 163, 148, 141, 135, 126, 115, 109]

# Check that an invalid removal or setting raises an error naming the system and the setting.
for settings, names in [
    ({'removal': 'slow'}, ('removal', "'gradual'", "'once'")),
    ({'removal': 'once', 'removal_params': {'keep': 0.5, 'rate': 0.1}}, ('removal_params', "'rate'")),
    ({'removal': 'once'}, ('removal_params', "'keep'")),
    ({'strategy': 'targeted', 'removal_params': {'rate': 0.1}}, ('removal_params', 'strategy')),
    ({'removal_params': {'keep': 0.5}}, ('removal_params', "'keep'")),
    ({'removal_params': [('rate', 0.1)]}, ('removal_params',)),
]:
    pattern = '(?s)' + ''.join(f'(?=.*{re.escape(name)})' for name in ("'system'", *names))
    with expect_error(ValidationError, pattern):
        NetworkAttackSystem(random_state=0, **settings).prepare()

# Check that the nodes kept with probability 0 are removed in the first step, and no node later.
keep = np.ones(10)
keep[[2, 5, 7]] = 0.0
nodes = FailingElement('nodes', space=NetworkSpace(nx.cycle_graph(10)))
removal = AttackInteraction('removal', strategy='random', removal='once', keep=keep)
system = System('attack', elements=[nodes], interactions=[removal], random_state=0)
trajectory = system.prepare().simulate(horizon=4)
assert sorted(trajectory.get_network(1).get_graph().nodes) == [0, 1, 3, 4, 6, 8, 9]
assert all(len(trajectory.get_network(frame).nodes) == 7 for frame in range(1, 5))

# Check that random site removal keeps about the share `keep` of the nodes and the induced subgraph afterwards.
graph = nx.gnp_random_graph(2000, 0.002, seed=1)
trajectory = _once(graph, 0.4)
kept = trajectory.get_network(1).get_graph()
assert abs(kept.number_of_nodes() - 800) <= 70
induced = {tuple(sorted(edge)) for edge in graph.subgraph(kept.nodes).edges}
for frame in (1, 2, 3):
    network = trajectory.get_network(frame).get_graph()
    assert sorted(network.nodes) == sorted(kept.nodes)
    assert {tuple(sorted(edge)) for edge in network.edges} == induced

# Check that a kept probability of the degree removes exactly the nodes of initial degree 6 or more.
graph = nx.gnp_random_graph(500, 0.01, seed=2)
kept = _once(graph, lambda k: 0.0 if k >= 6 else 1.0).get_network(1).get_graph()
assert sorted(kept.nodes) == sorted(node for node, degree in graph.degree() if degree < 6)

# Check that two runs of the random removal once with one seed keep the same nodes.
graph = nx.gnp_random_graph(300, 0.02, seed=3)
first, second = (sorted(_once(graph, 0.5, random_state=2).get_network(1).get_graph().nodes) for _ in range(2))
assert first == second
assert 0 < len(first) < 300

# Check that a targeted removal once removes the tenth of the nodes of the largest degree in the first step.
graph = nx.barabasi_albert_graph(1000, 2, seed=0)
trajectory = _once(graph, 0.9, strategy='targeted')
kept = set(trajectory.get_network(1).get_graph().nodes)
removed = set(graph.nodes) - kept
assert len(removed) == 100
assert all(len(trajectory.get_network(frame).nodes) == 900 for frame in (2, 3))
degrees = dict(graph.degree())
assert max(degrees[node] for node in kept) <= min(degrees[node] for node in removed)

# Check that a targeted removal once with a kept probability of the degree raises an error naming both.
for keep in [{1: 0.5}, lambda k: 0.5]:
    system = NetworkAttackSystem(strategy='targeted', removal='once', removal_params={'keep': keep}, random_state=0)
    with expect_error(ValidationError, r'keep.*strategy'):
        system.prepare()

# Check that a kept probability by degree that lacks a degree or leaves `[0, 1]` names `keep` and the degree.
for keep, degree in [({0: 1.0, 1: 1.0}, '2'), ({0: 1.0, 1: 1.5, 2: 1.0}, '1'), (lambda k: 2.0 if k == 2 else 1.0, '2')]:
    params = {'keep': keep}
    system = NetworkAttackSystem(graph=nx.path_graph(5), strategy='random', removal='once', removal_params=params)
    with expect_error(ValidationError, rf'keep.*{degree}'):
        system.prepare()

# Check that the giant component of the kept graph is large above `<k>/<k(k-1)>` and small below it.
graph = nx.gnp_random_graph(2000, 0.002, seed=1)
degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
np.testing.assert_allclose(degrees.mean() / (degrees * (degrees - 1)).mean(), 0.25, rtol=0.0, atol=0.03)
assert _giant(_once(graph, 0.6, until=1).get_network(1).get_graph()) > 0.7
assert _giant(_once(graph, 0.15, until=1).get_network(1).get_graph()) < 0.1
