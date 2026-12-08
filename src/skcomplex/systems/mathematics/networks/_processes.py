"""Network systems.

The module covers diffusion and PageRank on graphs.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import networkx as nx
import numpy as np

from ....core.components.laws.utils import laplacian
from ....core.components.spaces import NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.dynamics import NetworkDynamicalSystem
from ...general.dynamics.types import Equations
from ..common.networks import NodeRankElement, PagerankInteraction


class NetworkDiffusionSystem(NetworkDynamicalSystem):
    """Diffusion on a network, `du_i/dt = D Σ_j A_ij (u_j - u_i)`.

    The diffusion spreads a unit mass to every node.

    The total is conserved, and on a connected graph the content of every node tends to `1 / n`. The system has the
    contents `nodes.u`. The frames come every `dt = 0.1` units of time by default, so a frame index is not a time, and
    `trajectory.times` gives the time of every frame.

    `simulate()` runs to time 10 in frames 0.1 apart by default.

    Args:
        graph:
            The undirected NetworkX graph, or `None` for Zachary's karate club.

        D:
            The diffusion coefficient of every link.

        source:
            The index, in node order, of the node that holds the whole mass at the start.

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
        - Thurner et al. 2018
        - Jensen 2023

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import NetworkDiffusionSystem
        >>> NetworkDiffusionSystem(graph=nx.path_graph(4)).prepare().simulate(horizon=0.0).get_values('nodes.u').shape
        (1, 4)
    """

    _horizon = np.arange(101) * 0.1

    _topics = ('network', 'diffusion', 'graph laplacian', 'ode')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        D: float = 1.0,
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
            label=label,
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
        self.D = D
        self.source = source

    def _get_graph(self) -> nx.Graph:
        """Return the graph, Zachary's karate club by default."""
        return nx.karate_club_graph() if self.graph is None else self.graph

    def _get_states(self) -> dict[str, object]:
        """Return the content, one at the source and zero elsewhere."""
        initial = np.zeros(self._get_graph().number_of_nodes())
        initial[self.source] = 1.0
        return {'u': initial}

    def _get_parameters(self) -> dict[str, object]:
        """Return the diffusion constant."""
        return {'D': self.D}

    def _get_equations(self) -> Equations:
        """Return the diffusion `D L u` of the content by the graph Laplacian."""
        return {'u': lambda s: s.D * laplacian(s.target.u)}


class PagerankSystem(BaseSystem):
    """The PageRank iteration `r_i' = (1 - d) / n + d Σ_j A_ij r_j / k_j`.

    The network is undirected.

    The ranks start uniform, stay normalized, and converge to the PageRank of the graph. Every node needs a link. The
    system has the ranks `pages.rank`.

    `simulate()` runs to time 50 in frames 1 apart by default.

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

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import PagerankSystem
        >>> PagerankSystem(graph=nx.cycle_graph(5)).prepare().system_.elements[0].rank.tolist()
        [0.2, 0.2, 0.2, 0.2, 0.2]
    """

    _horizon = np.arange(51.0)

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
