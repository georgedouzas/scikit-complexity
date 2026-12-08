"""Hypergraphs.

The module covers the random uniform hypergraph and its projection, the size-biased random walk across hyperedges, and
the simplicial complex that grows by triangles.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import xgi
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import neighbors, reduction
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.networks import NetworkNodeElement, VertexElement

MIN_SIZE = 2


class SimplexElement(Element):
    """Triangle of a growing simplicial complex, with its age in steps.

    Args:
        label:
            The label of the triangle or the group on the triangles.

        age:
            The number of steps since the triangle joined.

        space:
            The network whose hyperedges hold one triangle each, or `None` for one triangle.

    Attributes:
        default_visual_:
            How the triangle is drawn by default, the `_visual` of its class.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import SimplexElement
        >>> SimplexElement('triangles').age
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        age: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space, on='hyperedges' if space is not None else None)
        self.age = age


class WalkerDensityElement(Element):
    """Probability that a random walker is at a node of a hypergraph.

    The node has the weight `D`.

    Args:
        label:
            The label of the node or the group on the nodes.

        p:
            The probability of the walker at the node.

        D:
            The total weight of the moves out of the node, the sum of `(|e| - 1)^2` over its hyperedges `e`.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Attributes:
        default_visual_:
            How the node is drawn by default, the `_visual` of its class.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import WalkerDensityElement
        >>> WalkerDensityElement('node', D=4.0).D
        4.0
    """

    _visual = ('sites', {'states': ['p'], 'low': 0.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        p: Annotated[object, RealSet.closed(0, 1)] = 0.0,
        D: Annotated[object, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.p = p
        self.D = D


class SimplexAgeingInteraction(Interaction):
    """Ageing of every triangle of a simplicial complex by one per step.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group on the triangles.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import SimplexAgeingInteraction
        >>> SimplexAgeingInteraction('ageing').target
        'triangles'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'triangles') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the ageing of every triangle.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        triangles = context.target
        self.laws_: list[BaseLaw] = [UpdateLaw(triangles.age, triangles.age + 1)]


class SizeBiasedMoveInteraction(Interaction):
    """Moves of a random walker across a hyperedge.

    The walker moves to every other member with weight `|e| - 1`.

    A walker at node `i` moves to node `j` at rate `T_ij = k_ij / D_i`, where `k_ij = sum_e (|e| - 1)` over the
    hyperedges `e` that hold both, and `D_i = sum_j k_ij`. On a hyperedge, the focal member gains `(|e| - 1) p_j / D_j`
    from every other member `j` and loses `(|e| - 1)^2 p_i / D_i`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        among:
            The path of the group of walker densities on the nodes.

        along:
            `'hyperedges'`, the hyperedges the walker moves across.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import SizeBiasedMoveInteraction
        >>> SizeBiasedMoveInteraction('moves', among='nodes').among
        'nodes'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role = 'nodes',
        along: str | None = 'hyperedges',
        along_params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flow into and out of the focal member across one hyperedge.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        weight = len(s.others)
        member = s.member
        inflow = reduction(s.members.p / s.members.D, over=s.members) - member.p / member.D
        self.laws_: list[BaseLaw] = [
            RateLaw(member.p.diff(s.t), weight * inflow - weight**2 * member.p / member.D),
        ]


class HypergraphRandomWalkSystem(BaseSystem):
    """The size-biased random walk on a hypergraph, `p_j' = sum_i p_i T_ij - p_j`.

    The walk starts from one node.

    A walker at node `i` moves to node `j` at rate `T_ij = k_ij / sum_l k_il`, with `k_ij = sum_e (|e| - 1) e_i e_j`
    over the hyperedges `e` of the incidence matrix, so large hyperedges carry more of the walk, as in Carletti et al.
    The probability of the walker spreads from the source, keeps its sum of 1, and settles on the stationary
    distribution `p_i = D_i / sum_l D_l`, with `D_i = sum_e (|e| - 1)^2 e_i` the weight of the hyperedges of `i`. The
    system has the probabilities `nodes.p` and the weights `nodes.D`.

    `simulate()` runs to time 20 in frames 0.1 apart by default.

    Args:
        hypergraph:
            The XGI hypergraph, or `None` for a random hypergraph of 30 nodes with hyperedges of sizes 2 to 5.

        source:
            The node the walker starts at.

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
        - Carletti et al. 2020
        - Majhi et al. 2022

    Examples:
        >>> import xgi
        >>> from skcomplex.systems.mathematics.networks import HypergraphRandomWalkSystem
        >>> system = HypergraphRandomWalkSystem(
        ...     hypergraph=xgi.Hypergraph([[0, 1, 2], [2, 3]]), random_state=0
        ... ).prepare().system_
        >>> system.elements[0].D.tolist()
        [4.0, 4.0, 5.0, 1.0]
    """

    _horizon = np.arange(201) * 0.1

    _topics = ('hypergraph', 'random walk', 'master equation', 'ode')

    def __init__(
        self,
        *,
        hypergraph: xgi.Hypergraph | None = None,
        source: int = 0,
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
        self.hypergraph = hypergraph
        self.source = source

    def _build_system(self) -> System:
        """Return the size-biased random walk `p_j' = sum_i p_i T_ij - p_j` from one node."""
        hypergraph = self.hypergraph
        if hypergraph is None:
            hypergraph = xgi.fast_random_hypergraph(30, [0.1, 0.01, 0.001, 0.0005], seed=self.random_state)
        space = NetworkSpace(nx.empty_graph(sorted(hypergraph.nodes)), hyperedges=hypergraph)
        prepared = space.prepare()
        weights = np.zeros(prepared.size_)
        for hyperedge in prepared.hyperedges_:
            weights[list(hyperedge)] += (len(hyperedge) - 1) ** 2
        probabilities = np.zeros(prepared.size_)
        probabilities[self.source] = 1.0
        nodes = WalkerDensityElement('nodes', p=probabilities, D=np.maximum(weights, 1.0), space=space)
        return System(self.label, elements=[nodes], interactions=[SizeBiasedMoveInteraction('moves')])


class GrowingSimplicialComplexSystem(BaseSystem):
    """A simplicial complex that grows by gluing one triangle per step along an edge.

    The edge is drawn uniformly.

    The complex starts as one triangle, and every step one node joins and forms a triangle with the ends of an edge
    drawn uniformly, adding two edges, as the network geometry with flavor `s = 0` of Bianconi and Rahmede in two
    dimensions. A node gains triangles in proportion to its degree, so the degrees follow the power law `P(k) ~ k^-3` of
    preferential attachment, and every triangle ages by one per step. The system has the groups `nodes`, `links`, and
    `triangles`, and the arrival `growth`.

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

    Args:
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
        - Bianconi and Rahmede 2016
        - Majhi et al. 2022

    Examples:
        >>> from skcomplex.systems.mathematics.networks import GrowingSimplicialComplexSystem
        >>> trajectory = GrowingSimplicialComplexSystem(random_state=0).prepare().simulate(horizon=10)
        >>> trajectory.get_network(-1).hyperedges.shape
        (11, 3)
    """

    _horizon = 300

    _topics = ('simplicial complex', 'hypergraph', 'growth', 'network geometry', 'scale-free')

    def __init__(
        self,
        *,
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

    @staticmethod
    def _get_bookkeeping() -> list[Interaction]:
        """Return the updates that age every node and read its degree from the edges.

        The updates run at the start of a step.
        """
        return [
            Interaction(
                'ageing',
                roles={'target': 'nodes'},
                laws=lambda s: [UpdateLaw(s.target.age, s.target.age + 1, increment=True)],
            ),
            Interaction(
                'degree',
                roles={'target': 'nodes'},
                laws=lambda s: [UpdateLaw(s.target.degree, neighbors(1))],
            ),
        ]

    def _build_system(self) -> System:
        """Return a simplicial complex that grows by gluing one triangle per step along an edge."""
        space = NetworkSpace(nx.complete_graph(3), hyperedges=[[0, 1, 2]])
        nodes = VertexElement('nodes', age=1.0, space=space)
        links = Element('links', space=space, on='edges')
        triangles = SimplexElement('triangles', space=space)
        request = {'hyperedge': 3, 'values': (('age', 0.0),)}
        growth = Interaction('growth', laws=[UpdateLaw(None, 1, request='add-node', request_params=request)])
        ageing = SimplexAgeingInteraction('triangle_ageing')
        return System(
            self.label,
            elements=[nodes, links, triangles],
            interactions=[growth, ageing, *self._get_bookkeeping()],
            space=space,
        )


class HypergraphNodeElement(NetworkNodeElement):
    """Nodes of a hypergraph, each with its degree and clustering in the projection and its hyperedge degree.

    The projection links two nodes when they share a hyperedge, and the hyperedge degree of a node is the number of
    hyperedges it belongs to.

    Args:
        label:
            The label of the nodes.

        hyperdegree:
            The number of hyperedges of every node, one per node or shared.

        degree:
            The degree of every node in the projection, one per node or shared.

        clustering:
            The clustering coefficient of every node in the projection, one per node or shared.

        betweenness:
            The normalized betweenness centrality of every node, one per node or shared.

        community:
            The index of the community of every node, one per node or shared.

        n_members:
            The number of nodes, or `None` for one.

        space:
            The network with one node per site, or `None`.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import HypergraphNodeElement
        >>> HypergraphNodeElement('nodes', hyperdegree=[1.0, 2.0, 1.0], n_members=3).hyperdegree
        [1.0, 2.0, 1.0]
    """

    def __init__(
        self,
        label: str,
        *,
        hyperdegree: Annotated[object, NN] = 0.0,
        degree: Annotated[object, NN] = 0.0,
        clustering: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        betweenness: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        community: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(
            label,
            degree=degree,
            clustering=clustering,
            betweenness=betweenness,
            community=community,
            n_members=n_members,
            space=space,
        )
        self.hyperdegree = hyperdegree


class RandomUniformHypergraphSystem(BaseSystem):
    """The random uniform hypergraph and its projection.

    Every hyperedge joins `size` distinct nodes chosen uniformly at random.

    The `n_hyperedges` hyperedges are drawn independently, so the same set of nodes can repeat as two hyperedges, and
    the hypergraph holds every node from 0 to `n_nodes - 1`, isolated ones included. It is the higher-order analogue of
    the Erdős-Rényi graph. Its projection links two nodes when they share a hyperedge, and a node lies in a Poisson
    number of hyperedges of mean `c = size n_hyperedges / n_nodes` for many nodes. For 3-uniform hyperedges a node in
    `h` hyperedges has the local clustering `1 / (2h - 1)` and the projection the transitivity `1 / (1 + 2c)`, far above
    an Erdős-Rényi graph of the same mean degree, and a branching process over hyperedges gives the giant component
    `1 - u` with `u = exp(-c (1 - u^2))`. The system is static: the network space of its `system_` holds the
    projection as `system_.space.graph` and the `xgi.Hypergraph` as `system_.space.hyperedges`, which the systems that
    take a hypergraph, such as `HypergraphRandomWalkSystem`, accept. The system has the group `nodes` and their states
    `degree` and `clustering` in the projection and `hyperdegree`.

    `simulate()` runs to time 1 in frames 1 apart by default.

    Args:
        n_nodes:
            The number of nodes.

        n_hyperedges:
            The number of hyperedges.

        size:
            The number of nodes of every hyperedge, from 2 to `n_nodes`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the hyperedges, or `None` for fresh entropy.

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
        - Ghoshal et al. 2009
        - Newman 2009

    Examples:
        >>> from skcomplex.systems.mathematics.networks import RandomUniformHypergraphSystem
        >>> system = RandomUniformHypergraphSystem(n_nodes=10, n_hyperedges=4, size=3, random_state=0).prepare()
        >>> hypergraph = system.system_.space.hyperedges
        >>> hypergraph.num_nodes, hypergraph.num_edges
        (10, 4)
        >>> float(system.system_.elements[0].hyperdegree.sum())
        12.0
    """

    _horizon = np.arange(2.0)

    _topics = ('network', 'hypergraph', 'random graph', 'clustering', 'percolation')

    def __init__(
        self,
        *,
        n_nodes: int = 1000,
        n_hyperedges: int = 333,
        size: int = 3,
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
        self.n_hyperedges = n_hyperedges
        self.size = size

    def _check(self) -> None:
        """Raise an error for a size outside 2 to `n_nodes` or a negative number of hyperedges.

        Raises:
            ValidationError:
                The size is below 2 or above the number of nodes, or the number of hyperedges is negative, named in
                the message.
        """
        super()._check()
        if not MIN_SIZE <= self.size <= self.n_nodes:
            error_msg = (
                f'The size of the system RandomUniformHypergraphSystem {self.label!r} must be from {MIN_SIZE} to '
                f'n_nodes {self.n_nodes}, not {self.size!r}.'
            )
            raise ValidationError(error_msg)
        if self.n_hyperedges < 0:
            error_msg = (
                f'The n_hyperedges of the system RandomUniformHypergraphSystem {self.label!r} must not be negative, '
                f'not {self.n_hyperedges!r}.'
            )
            raise ValidationError(error_msg)

    def _draw_hyperedges(self) -> np.ndarray:
        """Return the hyperedges, one row of `size` distinct nodes each.

        Rows that repeat a node are drawn again until none does, which is uniform over the sets of distinct nodes.
        """
        rng = check_random_state(self.random_state)
        hyperedges = rng.integers(self.n_nodes, size=(self.n_hyperedges, self.size))
        while True:
            ordered = np.sort(hyperedges, axis=1)
            repeated = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1)
            if not repeated.any():
                return hyperedges
            hyperedges[repeated] = rng.integers(self.n_nodes, size=(int(repeated.sum()), self.size))

    def _build_system(self) -> System:
        """Return the static system of the projection of a random uniform hypergraph and its nodes."""
        hyperedges = self._draw_hyperedges()
        hypergraph = xgi.Hypergraph()
        hypergraph.add_nodes_from(range(self.n_nodes))
        hypergraph.add_edges_from(hyperedges.tolist())
        projection = nx.Graph()
        projection.add_nodes_from(range(self.n_nodes))
        projection.add_edges_from(xgi.to_graph(hypergraph).edges)
        clustering = nx.clustering(projection)
        nodes = HypergraphNodeElement(
            'nodes',
            hyperdegree=np.bincount(hyperedges.ravel(), minlength=self.n_nodes).astype(float),
            degree=np.asarray([projection.degree(node) for node in projection], dtype=float),
            clustering=np.asarray([clustering[node] for node in projection], dtype=float),
            n_members=self.n_nodes,
        )
        return System(self.label, elements=[nodes], space=NetworkSpace(projection, hyperedges=hypergraph))
