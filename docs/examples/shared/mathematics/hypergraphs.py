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
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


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


class SizeBiasedMoveInteraction(Interaction):
    """Moves of a random walker across a hyperedge.

    The walker moves to every other member with weight `|e| - 1`.

    A walker at node `i` moves to node `j` at rate `T_ij = k_ij / D_i`, where `k_ij = sum_e (|e| - 1)` over the
    hyperedges `e` that hold both, and `D_i = sum_j k_ij`. On a hyperedge, the focal member gains `(|e| - 1) p_j / D_j`
    from every other member `j` and loses `(|e| - 1)^2 p_i / D_i`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        group:
            The label of the group the laws read at the positions of a cell.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='hyperedges')`.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str = 'nodes',
        space: CellSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='hyperedges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flow into and out of the focal member across one hyperedge.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        weight = len(s.get_value(self.group, at='others'))
        p, d = s.get_value(f'{self.group}.p', at='member'), s.get_value(f'{self.group}.D', at='member')
        inflow = (
            reduction(
                s.get_value(f'{self.group}.p', at='members') / s.get_value(f'{self.group}.D', at='members'),
                over=s.get_value(self.group, at='members'),
            )
            - p / d
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=s.get_value(f'{self.group}.p', order=1, at='member'),
                rate=weight * inflow - weight**2 * p / d,
            ),
        ]


class HypergraphRandomWalkSystem(BaseSystem):
    """The size-biased random walk on a hypergraph, `p_j' = sum_i p_i T_ij - p_j`.

    The walk starts from one node.

    A walker at node `i` moves to node `j` at rate `T_ij = k_ij / sum_l k_il`, with `k_ij = sum_e (|e| - 1) e_i e_j`
    over the hyperedges `e` of the incidence matrix, so large hyperedges carry more of the walk, as in Carletti et al.
    The probability of the walker spreads from the source, keeps its sum of 1, and settles on the stationary
    distribution `p_i = D_i / sum_l D_l`, with `D_i = sum_e (|e| - 1)^2 e_i` the weight of the hyperedges of `i`. The
    system has the probabilities `nodes.p` and the weights `nodes.D`.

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
    """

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
        return System(self.label, components=[nodes, SizeBiasedMoveInteraction('moves')])


__all__: list[str] = [
    'HypergraphRandomWalkSystem',
    'SizeBiasedMoveInteraction',
    'WalkerDensityElement',
]
