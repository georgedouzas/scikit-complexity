"""Node-merging network of Kim and coauthors.

Linked nodes merge and newcomers arrive, which builds hubs at a fixed size.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import neighbors
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state

DEGREE_VISUAL = ('sites', {'states': ['degree']})


class MergingNodeElement(Element):
    """Node of the node-merging network, with its degree.

    A map of the system reads the degree from the edges at the start of every step.

    Args:
        label:
            The label of the node group.

        degree:
            The number of edges of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import MergingNodeElement
        >>> MergingNodeElement('nodes').degree
        0.0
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


class NodeMergingSystem(BaseSystem):
    """The node-merging network of Kim and coauthors.

    Its merging of linked nodes builds hubs without growth.

    The network starts as a random tree of `n_nodes` nodes. Every step a node drawn uniformly merges with one of its
    neighbours drawn uniformly into one node that keeps the union of their links, and a new node joins `edges` nodes
    drawn uniformly, so the network keeps its size (Thurner et al. 2018, section 4.5.4.6). Merging adds the links of the
    neighbour to the node, so well-linked nodes absorb more links, and the degrees follow a fat-tailed, q-exponential
    distribution with hubs far above the degrees of a random graph. The system has the groups `nodes` and `links`, the
    merging `merging`, and the arrival `arrival`.

    `simulate()` runs to time 10000 by default, in frames at the default spacing of its form.

    Args:
        n_nodes:
            The number of nodes.

        edges:
            The number of links of every new node.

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
        - Kim, Trusina, Minnhagen, and Sneppen 2005
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.mathematics.networks import NodeMergingSystem
        >>> trajectory = NodeMergingSystem(n_nodes=50, random_state=0).prepare().simulate(horizon=20)
        >>> network = trajectory.get_network(-1)
        >>> len(network.nodes), len(network.sources)
        (50, 49)
    """

    _horizon = 10000

    _topics = ('network', 'merging', 'edge contraction', 'scale-free', 'non-growing network')

    def __init__(
        self,
        *,
        n_nodes: int = 500,
        edges: int = 1,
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
        self.edges = edges

    def _build_system(self) -> System:
        """Return the node-merging network of Kim and coauthors, whose merging builds hubs."""
        graph = nx.random_labeled_tree(self.n_nodes, seed=check_random_state(self.random_state))
        merging = Interaction(
            'merging',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(None, 1, request='contract-edge', request_params={'one': True})],
        )
        arrival = Interaction(
            'arrival',
            laws=[UpdateLaw(None, 1, request='add-node', request_params={'edges': self.edges})],
        )
        space = NetworkSpace(graph)
        nodes = MergingNodeElement('nodes', space=space)
        edges = Element('links', space=space, on='edges')
        degree = Interaction(
            'degree',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(s.target.degree, neighbors(1))],
        )
        return System(
            self.label,
            elements=[nodes, edges],
            interactions=[merging, arrival, degree],
            space=space,
        )
