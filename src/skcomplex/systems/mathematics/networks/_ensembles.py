"""Random graph ensembles, Kronecker and configuration-model graphs, robustness.

The robustness is that of networks.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import components, mod, neighbors, reduction, where
from ....core.components.spaces import BaseSpace, Neighborhood, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from ..common.networks import NetworkNodeElement
from ..common.networks._regulated_node import ACTIVITY_VISUAL
from ..common.networks._vertex import DEGREE_VISUAL

ENSEMBLES = ('erdos_renyi', 'watts_strogatz', 'newman_watts')
STRATEGIES = ('random', 'targeted')
REMOVALS: dict[str, dict[str, object]] = {'gradual': {'rate': 0.01}, 'once': {}}
REMOVAL_KEYS = {'gradual': ('rate',), 'once': ('keep',)}
MATRIX_DIMENSIONS = 2


class DependentNodeElement(Element):
    """Nodes of two interdependent networks, each functional or not by its value `active`.

    A node stands for a pair of nodes, one of each network, that depend on each other.

    Args:
        label:
            The label of the nodes.

        active:
            Whether a node is functional, 1 or 0, one per node or shared.

        space:
            The network of two layers with one node per site, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import DependentNodeElement
        >>> DependentNodeElement('nodes', active=0.0).active
        0.0
    """

    _visual = ACTIVITY_VISUAL

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.active = active


class InterdependenceInteraction(Interaction):
    """Failure of every node that leaves the giant component of the functional nodes of either network.

    The steps alternate between the two networks: even steps keep the nodes of the giant component of the graph of the
    network, and odd steps those of the giant component of the layer `layer`, among the nodes functional so far.

    Args:
        label:
            The label of the interaction.

        target:
            The nodes whose values `active` the cascade sets.

        layer:
            The name of the layer of the second network.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import InterdependenceInteraction
        >>> InterdependenceInteraction('cascade').layer
        'dependent'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'nodes', layer: str = 'dependent') -> None:
        super().__init__(label)
        self.target = target
        self.layer = layer

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the activity that survives the giant component of the network of the step as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        node = context.target
        both = node.active * node.other.active
        first = components(both, kind='giant')
        second = components(both, kind='giant', neighborhood=Neighborhood('adjacency', {'layer': self.layer}))
        self.laws_: list[BaseLaw] = [
            UpdateLaw(node.active, node.active * where(mod(context.t, 2) < 1, first, second)),
        ]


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

    Examples:
        >>> from skcomplex.systems.mathematics.networks import EnsembleNodeElement
        >>> EnsembleNodeElement('nodes', degree=2.0).degree
        2.0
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

    Examples:
        >>> from skcomplex.systems.mathematics.networks import LatticeLinkElement
        >>> LatticeLinkElement('links', first=0.0, second=1.0).second
        1.0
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
        super().__init__(label, space=space, on='edges' if space is not None else None)
        self.first = first
        self.second = second
        self.added = added


class FailingElement(Element):
    """Nodes of a network under failures or attacks, each with its degree `degree`.

    Args:
        label:
            The label of the nodes.

        degree:
            The initial number of edges of every node, one per node or shared.

        space:
            The network with one node per site, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import FailingElement
        >>> FailingElement('nodes', degree=3.0).degree
        3.0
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

    Examples:
        >>> from skcomplex.systems.mathematics.networks import AttackInteraction
        >>> AttackInteraction('removal', strategy='random', removal='once', keep=0.5).removal
        'once'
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
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context.target.degree, degree),
            UpdateLaw(None, removal, request='remove-node'),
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

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import NetworkAttackSystem
        >>> trajectory = NetworkAttackSystem(n_nodes=50, random_state=0).prepare().simulate(horizon=3)
        >>> int(trajectory.get_network(-1).nodes.size) < 50
        True
        >>> graph = nx.gnp_random_graph(200, 0.02, seed=1)
        >>> system = NetworkAttackSystem(
        ...     graph=graph, strategy='random', removal='once', removal_params={'keep': 0.4}, random_state=0)
        >>> trajectory = system.prepare().simulate(horizon=2)
        >>> 50 < int(trajectory.get_network(1).nodes.size) < 110
        True
    """

    _horizon = 100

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

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.mathematics.networks import RandomGraphEnsemblesSystem
        >>> system = RandomGraphEnsemblesSystem(
        ...     n_nodes=40, ensemble='watts_strogatz', steps=5, random_state=0).prepare()
        >>> trajectory = system.simulate(horizon=5)
        >>> int(trajectory.get_network(-1).sources.size)
        80
        >>> system = RandomGraphEnsemblesSystem(
        ...     n_nodes=40, ensemble='newman_watts', rewiring=1.0, steps=1, random_state=0)
        >>> system = system.prepare()
        >>> int(system.simulate(horizon=1).get_network(-1).sources.size)
        160
    """

    _horizon = 100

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
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(s.target.degree, neighbors(1))],
        )

    @staticmethod
    def _get_variable_network(space: NetworkSpace) -> list[Element]:
        """Return the groups on the nodes and the edges of a network, which grow and shrink with it."""
        return [EnsembleNodeElement('nodes', space=space), Element('links', space=space, on='edges')]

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
        """Return the components of the system built from its model parameters."""
        self._check_ensemble()
        if self.ensemble == 'erdos_renyi':
            space = NetworkSpace(nx.empty_graph(self.n_nodes, create_using=nx.DiGraph if self.directed else nx.Graph))
            rate = self.mean_degree / self.steps if self.directed else self.mean_degree / 2 / self.steps
            groups = RandomGraphEnsemblesSystem._get_variable_network(space)
            linking = Interaction(
                'linking',
                roles={'target': 'nodes'},
                params={'rate': rate},
                laws=lambda s: [UpdateLaw(None, s.rate, request='add-edge', request_params={'direction': 'out'})],
            )
            return System(
                self.label,
                elements=groups,
                interactions=[RandomGraphEnsemblesSystem._get_degree(), linking],
                space=space,
            )
        ring = nx.watts_strogatz_graph(self.n_nodes, int(self.mean_degree), 0.0)
        space = NetworkSpace(ring)
        ends = np.sort(np.asarray(ring.edges(), dtype=float).reshape(-1, 2), axis=1)
        nodes = EnsembleNodeElement('nodes', position=np.arange(self.n_nodes, dtype=float), space=space)
        links = LatticeLinkElement('links', first=ends[:, 0], second=ends[:, 1], space=space)
        rate = 1 - (1 - self.rewiring) ** (1 / self.steps)
        reach = int(self.mean_degree) // 2
        name, get_laws = ('rewiring', self._get_rewiring)
        if self.ensemble == 'newman_watts':
            name, get_laws = ('shortcuts', self._get_shortcuts)
        change = Interaction(name, among='nodes', along='edges', laws=lambda s: get_laws(s, rate, reach))
        return System(
            self.label,
            elements=[nodes, links],
            interactions=[RandomGraphEnsemblesSystem._get_degree(), change],
            space=space,
        )

    @staticmethod
    def _get_rewiring(edge: SimpleNamespace, rate: float, reach: int) -> list[BaseLaw]:
        """Return the rewiring of a link of the ring that has not been rewired yet.

        The link keeps its lattice end and moves the other one, as `nx.watts_strogatz_graph` does. The lattice end of
        the link from the place `i` to the place `i + j` is `i`, which comes last in node order when the link wraps
        around the ring. A rewired link has left the places it joined, so it is never rewired again.
        """
        moved = (edge.source.position - edge.edge.first) ** 2 + (edge.target.position - edge.edge.second) ** 2
        chance = rate * where(moved < 1, 1, 0)
        wraps = where(edge.edge.second - edge.edge.first > reach, 1, 0)
        return [
            UpdateLaw(None, chance * (1 - wraps), request='rewire'),
            UpdateLaw(None, chance * wraps, request='rewire', request_params={'keep': 'target'}),
        ]

    @staticmethod
    def _get_shortcuts(edge: SimpleNamespace, rate: float, reach: int) -> list[BaseLaw]:
        """Return the shortcut of a link of the ring that has not added one yet.

        The shortcut leaves the lattice end of the link for a random node, as `nx.newman_watts_strogatz_graph` does, and
        the request marks the link `added` when it fires. The lattice end of the link from the place `i` to the place `i
        + j` is `i`, which comes last in node order when the link wraps around the ring. A shortcut starts marked, so it
        adds no shortcut of its own.
        """
        chance = rate * (1 - edge.edge.added)
        wraps = where(edge.edge.second - edge.edge.first > reach, 1, 0)
        marked = (('added', 1.0),)
        return [
            UpdateLaw(
                None,
                chance * (1 - wraps),
                request='add-edge',
                request_params={'values': marked, 'mark': 'added'},
            ),
            UpdateLaw(
                None,
                chance * wraps,
                request='add-edge',
                request_params={'keep': 'target', 'values': marked, 'mark': 'added'},
            ),
        ]


class KroneckerGraphSystem(BaseSystem):
    """The Kronecker graph of two graphs.

    Its adjacency matrix is the Kronecker product of theirs.

    The node `(i, j)` joins `(k, l)` when `i` joins `k` in the first graph and `j` joins `l` in the second (Gros 2015,
    exercise of chapter 1). The degree of `(i, j)` is the product of the degrees of `i` and `j`, so the mean degree is
    the product of the mean degrees, and the degree distribution is the distribution of the products. The system has the
    group `nodes` and their states `degree` and `clustering`.

    `simulate()` runs to time 1 in frames 1 apart by default.

    Args:
        first:
            The first graph, or `None` for a Barabási-Albert graph of 30 nodes with two edges per new node.

        second:
            The second graph, or `None` for a Barabási-Albert graph of 20 nodes with one edge per new node.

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
        - Leskovec et al. 2010
        - Gros 2015

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import KroneckerGraphSystem
        >>> KroneckerGraphSystem(
        ...     first=nx.path_graph(3), second=nx.path_graph(2), random_state=0
        ... ).prepare().system_.elements[0].n_members
        6
    """

    _horizon = np.arange(2.0)

    _topics = ('network', 'kronecker product', 'random graph', 'degree distribution')

    @staticmethod
    def _get_static_system(label: str, graph: nx.Graph) -> System:
        """Return the system of a static network whose nodes hold their degree and clustering."""
        clustering = nx.clustering(graph)
        nodes = NetworkNodeElement(
            'nodes',
            degree=np.asarray([graph.degree(node) for node in graph], dtype=float),
            clustering=np.asarray([clustering[node] for node in graph], dtype=float),
            n_members=graph.number_of_nodes(),
        )
        return System(label, elements=[nodes], space=NetworkSpace(graph))

    def __init__(
        self,
        *,
        first: nx.Graph | None = None,
        second: nx.Graph | None = None,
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
        self.first = first
        self.second = second

    def _build_system(self) -> System:
        """Return the system of the network and its nodes."""
        rng = check_random_state(self.random_state)
        first = nx.barabasi_albert_graph(30, 2, seed=int(rng.integers(2**31))) if self.first is None else self.first
        second = nx.barabasi_albert_graph(20, 1, seed=int(rng.integers(2**31))) if self.second is None else self.second
        graph = nx.convert_node_labels_to_integers(nx.tensor_product(first, second), label_attribute='pair')
        return KroneckerGraphSystem._get_static_system(self.label, graph)


class ConfigurationModelSystem(BaseSystem):
    """The configuration model.

    It is the maximally random network of a given degree sequence.

    Every node gets as many half-links as its degree, and pairs of half-links drawn uniformly at random become links
    (Jensen 2023, section 8.5.1, and Thurner et al. 2018, section 4.5.1). Without a degree sequence the degrees are
    drawn from the power law `P(k) ~ k^-exponent` for `k >= min_degree`, cut at `sqrt(n_nodes)`, and one half-link is
    added to a random node when their sum is odd. The pairing leaves self-loops and multilinks, which the rewiring of
    Thurner et al. removes while it keeps every degree. A neighbour has the mean degree `<k²> / <k>`, above the mean
    degree, the friendship paradox. With `directed` every node has an in-degree and an out-degree, the out-stubs are
    paired uniformly with the in-stubs, and the rewiring swaps the targets of two links, which keeps both degrees of
    every node. Drawn sequences come from the same power law, and one stub is added to random nodes of the smaller sum
    until the sums agree. The system has the group `nodes` and their states `degree`, the total degree, and
    `clustering`.

    `simulate()` runs to time 1 in frames 1 apart by default.

    Args:
        degrees:
            The degree of every node, the pair of the in-degree and the out-degree sequences when `directed`, or `None`
            for degrees drawn from the power law.

        n_nodes:
            The number of nodes of the drawn degrees.

        exponent:
            The exponent of the power law of the drawn degrees.

        min_degree:
            The smallest drawn degree.

        simple:
            Whether self-loops and multilinks are rewired away, or dropped, which lowers some degrees.

        directed:
            Whether the graph is directed, with links from out-stubs to in-stubs.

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
            The degree sum of a given sequence is odd, the in-degrees and out-degrees of a directed graph have
            different sums, or rewiring cannot make the graph simple.

    References:
        - Molloy and Reed 1995
        - Jensen 2023
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.mathematics.networks import ConfigurationModelSystem
        >>> system = ConfigurationModelSystem(degrees=[3, 3, 2, 2, 2], random_state=0).prepare().system_
        >>> system.elements[0].degree.tolist()
        [3.0, 3.0, 2.0, 2.0, 2.0]
        >>> directed = ConfigurationModelSystem(
        ...     degrees=([1, 2, 1, 0], [2, 0, 1, 1]), directed=True, random_state=0
        ... ).prepare().system_
        >>> [degree for _, degree in directed.space.graph.in_degree]
        [1, 2, 1, 0]
    """

    _horizon = np.arange(2.0)

    _topics = ('network', 'configuration model', 'random graph', 'degree sequence', 'friendship paradox')

    def __init__(
        self,
        *,
        degrees: Sequence[int] | tuple[Sequence[int], Sequence[int]] | None = None,
        n_nodes: int = 1000,
        exponent: float = 2.5,
        min_degree: int = 2,
        simple: bool = True,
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
        self.degrees = degrees
        self.n_nodes = n_nodes
        self.exponent = exponent
        self.min_degree = min_degree
        self.simple = simple
        self.directed = directed

    @staticmethod
    def _get_matched_stubs(degrees: npt.NDArray[np.int64], rng: np.random.Generator) -> list[tuple[int, int]]:
        """Return the links of a uniformly random pairing of the half-links of the nodes.

        The links may hold loops and multilinks.
        """
        stubs = rng.permutation(np.repeat(np.arange(degrees.size), degrees))
        return [(int(first), int(second)) for first, second in stubs.reshape(-1, 2)]

    @staticmethod
    def _get_simple_links(links: list[tuple[int, int]], rng: np.random.Generator) -> list[tuple[int, int]]:
        """Return the links rewired until no self-loop or multilink is left.

        The rewiring keeps every degree.

        A self-loop or a repeated link and a link drawn at random are cut and their ends glued crosswise, as in the
        rewiring of Thurner et al. (2018, section 4.5.1.1).
        """
        links = [(min(link), max(link)) for link in links]
        for _ in range(100 * len(links)):
            seen: set[tuple[int, int]] = set()
            bad = []
            for index, link in enumerate(links):
                if link[0] == link[1] or link in seen:
                    bad.append(index)
                seen.add(link)
            if not bad:
                return links
            first = bad[int(rng.integers(len(bad)))]
            second = int(rng.integers(len(links)))
            (a, b), (c, d) = links[first], links[second]
            crossed = [(min(a, c), max(a, c)), (min(b, d), max(b, d))]
            if first != second and all(x != y and (x, y) not in seen for x, y in crossed):
                links[first], links[second] = crossed[0], crossed[1]
        error_msg = 'The degree sequence admits no simple graph reachable by rewiring. Give a sparser degree sequence.'
        raise ValidationError(error_msg)

    @staticmethod
    def _get_simple_directed_links(links: list[tuple[int, int]], rng: np.random.Generator) -> list[tuple[int, int]]:
        """Return the directed links rewired until no self-loop or repeated link is left.

        A self-loop or a repeated link `a -> b` and a link `c -> d` drawn at random swap their targets into `a -> d` and
        `c -> b`, which keeps every in-degree and out-degree.
        """
        links = list(links)
        for _ in range(100 * len(links)):
            seen: set[tuple[int, int]] = set()
            bad = []
            for index, link in enumerate(links):
                if link[0] == link[1] or link in seen:
                    bad.append(index)
                seen.add(link)
            if not bad:
                return links
            first = bad[int(rng.integers(len(bad)))]
            second = int(rng.integers(len(links)))
            (a, b), (c, d) = links[first], links[second]
            crossed = [(a, d), (c, b)]
            if first != second and all(x != y and (x, y) not in seen for x, y in crossed):
                links[first], links[second] = crossed[0], crossed[1]
        error_msg = 'The degree sequences admit no simple graph reachable by rewiring. Give sparser degree sequences.'
        raise ValidationError(error_msg)

    def _get_drawn_degrees(self, rng: np.random.Generator) -> npt.NDArray[np.int64]:
        """Return degrees drawn from the power law `P(k) ~ k^-exponent` from `min_degree` up to `sqrt(n_nodes)`."""
        support = np.arange(self.min_degree, max(self.min_degree, int(np.sqrt(self.n_nodes))) + 1)
        weights = support.astype(float) ** -self.exponent
        return np.asarray(rng.choice(support, size=self.n_nodes, p=weights / weights.sum()), dtype=np.int64)

    def _get_undirected_graph(self, rng: np.random.Generator) -> nx.Graph:
        """Return the undirected graph of the given or drawn degrees."""
        if self.degrees is None:
            drawn = self._get_drawn_degrees(rng)
            drawn[int(rng.integers(self.n_nodes))] += int(drawn.sum() % 2)
        else:
            drawn = np.asarray(self.degrees, dtype=np.int64)
            if drawn.sum() % 2:
                error_msg = f'The degrees sum to {int(drawn.sum())}. Give a degree sequence with an even sum.'
                raise ValidationError(error_msg)
        links = self._get_matched_stubs(drawn, rng)
        links = self._get_simple_links(links, rng) if self.simple else [link for link in links if link[0] != link[1]]
        graph = nx.Graph()
        graph.add_nodes_from(range(drawn.size))
        graph.add_edges_from(links)
        return graph

    def _get_directed_degrees(self, rng: np.random.Generator) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Return the in-degrees and the out-degrees, given or drawn, of equal sums.

        Drawn sequences gain one stub at random nodes of the smaller sum until the sums agree.

        Args:
            rng:
                The generator of the drawn degrees.

        Returns:
            degrees:
                The in-degrees and the out-degrees.

        Raises:
            ValidationError:
                The given sequences have different sums.
        """
        if self.degrees is not None:
            given = cast(tuple[Sequence[int], Sequence[int]], self.degrees)
            incoming, outgoing = np.asarray(given[0], dtype=np.int64), np.asarray(given[1], dtype=np.int64)
            if incoming.sum() != outgoing.sum():
                error_msg = (
                    f'The in-degrees sum to {int(incoming.sum())} and the out-degrees to {int(outgoing.sum())}. Give '
                    'in-degree and out-degree sequences of equal sums.'
                )
                raise ValidationError(error_msg)
            return incoming, outgoing
        incoming, outgoing = self._get_drawn_degrees(rng), self._get_drawn_degrees(rng)
        gap = int(incoming.sum() - outgoing.sum())
        smaller = outgoing if gap > 0 else incoming
        np.add.at(smaller, rng.integers(self.n_nodes, size=abs(gap)), 1)
        return incoming, outgoing

    def _get_directed_graph(self, rng: np.random.Generator) -> nx.DiGraph:
        """Return the directed graph of the given or drawn in-degrees and out-degrees.

        The in-stubs are permuted against the out-stubs.
        """
        incoming, outgoing = self._get_directed_degrees(rng)
        sources = np.repeat(np.arange(outgoing.size), outgoing)
        targets = rng.permutation(np.repeat(np.arange(incoming.size), incoming))
        links = [(int(source), int(target)) for source, target in zip(sources, targets, strict=True)]
        links = (
            self._get_simple_directed_links(links, rng)
            if self.simple
            else [link for link in links if link[0] != link[1]]
        )
        graph = nx.DiGraph()
        graph.add_nodes_from(range(incoming.size))
        graph.add_edges_from(links)
        return graph

    def _build_system(self) -> System:
        """Return the system of the network and its nodes."""
        rng = check_random_state(self.random_state)
        graph = self._get_directed_graph(rng) if self.directed else self._get_undirected_graph(rng)
        return KroneckerGraphSystem._get_static_system(self.label, graph)


class InterdependentNetworkCascadeSystem(BaseSystem):
    """The cascade of failures of Buldyrev between two interdependent networks.

    The cascade is that of Buldyrev et al., and the nodes of the networks depend on each other.

    Two Erdős-Rényi networks of the mean degree `mean_degree` share their nodes, every node of one depending on the node
    of the same index in the other, so a node is one pair of dependent nodes. An attack leaves every node functional
    with probability `p`. At even steps the nodes outside the giant component of the functional nodes of the first
    network fail, and at odd steps those outside that of the second network, until the cascade stops at the mutual giant
    component (Buldyrev et al. 2010, as Artime et al. 2025, section 5, Eqs. 9 to 11, review it). Its share `S` solves `S
    = p (1 - exp(-k S))²`, which has a solution above 0 only for `p` above `2.4554 / k`, where the networks collapse at
    once in a discontinuous transition. The system has the functional nodes `nodes.active` over the graph of the first
    network and the layer `dependent` of the second.

    `simulate()` runs to time 40 by default, in frames at the default spacing of its form.

    Args:
        n_nodes:
            The number of nodes of every network.

        mean_degree:
            The mean degree `k` of every network.

        p:
            The share of nodes the attack leaves functional.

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
        - Buldyrev et al. 2010
        - Artime et al. 2025

    Examples:
        >>> from skcomplex.systems.mathematics.networks import InterdependentNetworkCascadeSystem
        >>> system = InterdependentNetworkCascadeSystem(n_nodes=200, p=0.3, random_state=0).prepare()
        >>> int(system.simulate(horizon=20).get_values('nodes.active')[-1].sum())
        0
    """

    _horizon = 40

    _topics = ('network', 'interdependent networks', 'cascade', 'percolation', 'multilayer')

    def __init__(
        self,
        *,
        n_nodes: int = 2000,
        mean_degree: float = 4.0,
        p: float = 0.8,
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
        self.mean_degree = mean_degree
        self.p = p

    def _build_system(self) -> System:
        """Return the system of the network and its nodes."""
        rng = check_random_state(self.random_state)
        probability = self.mean_degree / (self.n_nodes - 1)
        first = nx.gnp_random_graph(self.n_nodes, probability, seed=int(rng.integers(2**31)))
        second = nx.gnp_random_graph(self.n_nodes, probability, seed=int(rng.integers(2**31)))
        functional = (rng.uniform(size=self.n_nodes) < self.p).astype(float)
        nodes = DependentNodeElement(
            'nodes',
            active=functional,
            space=NetworkSpace(first, layers={'dependent': second}),
        )
        cascade = InterdependenceInteraction('cascade', target='nodes', layer='dependent')
        return System(self.label, elements=[nodes], interactions=[cascade])
