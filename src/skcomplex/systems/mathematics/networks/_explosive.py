"""Explosive percolation.

Edges chosen by the Achlioptas product rule delay and sharpen the giant component.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import components
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable

SIZE_VISUAL = ('sites', {'states': ['cluster_size']})


class ClusterNodeElement(Element):
    """Node of a network with the number of nodes of its connected component.

    A map of the system reads the size from the edges at the start of every step, so it holds the size of the
    component in the network the requests of the step before left.

    Args:
        label:
            The label of the node group.

        cluster_size:
            The number of nodes of the connected component of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import ClusterNodeElement
        >>> ClusterNodeElement('nodes').cluster_size
        1.0
    """

    _visual = SIZE_VISUAL

    def __init__(
        self,
        label: str,
        *,
        cluster_size: Annotated[float, RealSet.closed_open(1, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.cluster_size = cluster_size


class ExplosivePercolationSystem(BaseSystem):
    """Explosive percolation.

    The Achlioptas product rule delays and sharpens the giant component.

    The network starts with `n_nodes` isolated nodes, and every step adds one edge. It draws `candidates` edges, each
    between two distinct nodes not yet joined drawn uniformly, and adds the one whose product of the sizes of the
    components it joins is smallest, the product rule of Achlioptas, D'Souza, and Spencer (2009). A map reads the size
    of the component of every node at the start of every step. With one candidate the edges are those of an Erdős-Rényi
    graph, whose giant component grows continuously from `t = 1/2` edges per node. With two candidates the rule
    suppresses large components until the giant component jumps in a narrow window near `t = 0.888`. The system has the
    size of the component of every node `nodes.cluster_size`.

    `simulate()` runs to time 1000 by default, in frames at the default spacing of its form.

    Args:
        n_nodes:
            The number of nodes.

        candidates:
            The number of candidate edges of every step.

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
        - Achlioptas, D'Souza, and Spencer 2009
        - Artime et al. 2025

    Examples:
        >>> from skcomplex.systems.mathematics.networks import ExplosivePercolationSystem
        >>> trajectory = ExplosivePercolationSystem(n_nodes=100, random_state=0).prepare().simulate(horizon=50)
        >>> len(trajectory.get_network(-1).sources)
        50
    """

    _horizon = 1000

    _topics = ('network', 'percolation', 'explosive percolation', 'Achlioptas process', 'giant component')

    def __init__(
        self,
        *,
        n_nodes: int = 1000,
        candidates: int = 2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('largest', group='nodes', variable='cluster_size', kind='max'),
        ),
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
        self.candidates = candidates

    @staticmethod
    def _get_product(node: SimpleNamespace) -> object:
        """Return the score of the product rule of a candidate edge.

        The score is the product of the sizes of the components the edge joins.
        """
        return node.cluster_size * node.source.cluster_size

    def _build_system(self) -> System:
        """Return explosive percolation, whose product rule delays and sharpens the giant component."""
        space = NetworkSpace(nx.empty_graph(self.n_nodes))
        nodes = ClusterNodeElement('nodes', space=space)
        links = Element('links', space=space, on='edges')
        interactions = [
            Interaction(
                'size',
                roles={'target': 'nodes'},
                laws=lambda s: [UpdateLaw(s.target.cluster_size, components(1, kind='size'))],
            ),
            Interaction(
                'linking',
                laws=[
                    UpdateLaw(
                        None,
                        1,
                        request='add-edge',
                        request_params={'candidates': self.candidates, 'score': self._get_product},
                    ),
                ],
            ),
        ]
        return System(self.label, elements=[nodes, links], interactions=interactions, space=space)
