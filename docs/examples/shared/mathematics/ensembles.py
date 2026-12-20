"""Random graph ensembles, Kronecker and configuration-model graphs, robustness.

The robustness is that of networks.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import networkx as nx
import numpy as np

from shared.mathematics.networks import NetworkNodeElement
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class KroneckerGraphSystem(BaseSystem):
    """The Kronecker graph of two graphs.

    Its adjacency matrix is the Kronecker product of theirs.

    The node `(i, j)` joins `(k, l)` when `i` joins `k` in the first graph and `j` joins `l` in the second (Gros 2015,
    exercise of chapter 1). The degree of `(i, j)` is the product of the degrees of `i` and `j`, so the mean degree is
    the product of the mean degrees, and the degree distribution is the distribution of the products. The system has the
    group `nodes` and their states `degree` and `clustering`.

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
    """

    _topics = ('network', 'kronecker product', 'random graph', 'degree distribution')

    @staticmethod
    def _get_static_system(label: str, graph: nx.Graph) -> System:
        """Return the system of a static network whose nodes hold their degree and clustering."""
        clustering = nx.clustering(graph)
        space = NetworkSpace(graph)
        nodes = NetworkNodeElement(
            'nodes',
            degree=np.asarray([graph.degree(node) for node in graph], dtype=float),
            clustering=np.asarray([clustering[node] for node in graph], dtype=float),
            space=space,
        )
        return System(label, elements=[nodes], space=space)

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


__all__: list[str] = [
    'KroneckerGraphSystem',
]
