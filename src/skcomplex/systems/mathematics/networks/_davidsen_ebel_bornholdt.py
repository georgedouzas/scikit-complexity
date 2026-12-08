"""Davidsen-Ebel-Bornholdt network.

Triadic closure and node turnover at a fixed size give high clustering.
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


class ClosingNodeElement(Element):
    """Node of the Davidsen-Ebel-Bornholdt network, with its degree.

    A map of the system reads the degree from the edges at the start of every step.

    Args:
        label:
            The label of the node group.

        degree:
            The number of edges of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import ClosingNodeElement
        >>> ClosingNodeElement('nodes').degree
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


class DavidsenEbelBornholdtSystem(BaseSystem):
    """The Davidsen-Ebel-Bornholdt network.

    Its triadic closure and node turnover give high clustering.

    The network starts as an Erdős-Rényi graph of `n_nodes` nodes and `links` links, `n_nodes` by default. Every step a
    node drawn uniformly joins two of its neighbours that are not yet joined, or, without such a pair, joins a node
    drawn uniformly. Then, with probability `turnover`, a node drawn uniformly leaves with its links and a new node
    takes its place with one link to a node drawn uniformly (Thurner et al. 2018, section 4.5.4.6). A closure always
    adds one link, and a turnover removes a node of mean degree `k` and adds one link, so the steady state has the mean
    degree `k = 1 + 1 / turnover`. Closing triangles keeps the clustering high, and since a node lies near many others
    in proportion to its degree, closure attaches preferentially, so hubs emerge as the turnover falls. The system has
    the groups `nodes` and `links`, the closure `closure`, and the turnover `turnover`.

    `simulate()` runs to time 10000 by default, in frames at the default spacing of its form.

    Args:
        n_nodes:
            The number of nodes.

        turnover:
            The probability that a node is replaced at a step.

        links:
            The number of links of the initial Erdős-Rényi graph, or `None` for `n_nodes`.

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
        - Davidsen, Ebel, and Bornholdt 2002
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.mathematics.networks import DavidsenEbelBornholdtSystem
        >>> trajectory = DavidsenEbelBornholdtSystem(n_nodes=50, random_state=0).prepare().simulate(horizon=20)
        >>> len(trajectory.get_network(-1).nodes)
        50
    """

    _horizon = 10000

    _topics = ('network', 'triadic closure', 'clustering', 'node turnover', 'non-growing network')

    def __init__(
        self,
        *,
        n_nodes: int = 200,
        turnover: float = 0.1,
        links: int | None = None,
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
        self.turnover = turnover
        self.links = links

    def _build_system(self) -> System:
        """Return the Davidsen-Ebel-Bornholdt network, whose closure and turnover give high clustering."""
        rng = check_random_state(self.random_state)
        graph = nx.gnm_random_graph(self.n_nodes, self.n_nodes if self.links is None else self.links, seed=rng)
        closure = Interaction(
            'closure',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(None, 1, request='close-triangle', request_params={'one': True})],
        )
        replacement = Interaction(
            'turnover',
            roles={'target': 'nodes'},
            params={'turnover': self.turnover},
            laws=lambda s: [UpdateLaw(None, s.turnover, request='replace-node', request_params={'one': True})],
        )
        space = NetworkSpace(graph)
        nodes = ClosingNodeElement('nodes', space=space)
        edges = Element('links', space=space, on='edges')
        degree = Interaction(
            'degree',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(s.target.degree, neighbors(1))],
        )
        return System(
            self.label,
            elements=[nodes, edges],
            interactions=[closure, replacement, degree],
            space=space,
        )
