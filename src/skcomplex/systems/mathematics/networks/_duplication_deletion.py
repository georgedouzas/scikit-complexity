"""Duplication-deletion network of Jensen.

Nodes die and duplicate, and the connectance settles at a steady value.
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


class DuplicatingNodeElement(Element):
    """Node of the duplication-deletion network, with its degree.

    A map of the system reads the degree from the edges at the start of every step.

    Args:
        label:
            The label of the node group.

        degree:
            The number of edges of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import DuplicatingNodeElement
        >>> DuplicatingNodeElement('nodes').degree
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


class DuplicationDeletionSystem(BaseSystem):
    """The steady-state duplication-deletion network of Jensen.

    Its connectance settles at Eq. 8.84.

    The network starts as an Erdős-Rényi graph of `n_nodes` nodes and the link probability `density`. Every step a node
    drawn uniformly leaves with its links with probability `kill`, and a parent drawn uniformly among the nodes left is
    duplicated: the offspring inherits each link of the parent with probability `inherit`, joins the parent with
    probability `parent`, and joins every node the parent does not join with probability `new` (Jensen 2023, section
    8.5.1). With `kill = 1` the network keeps `N` nodes, and its connectance converges to
    `C = (new (N - 2) + parent) / (N - 1 + (new - inherit) (N - 2))`, Eq. 8.84. Accurate duplication, with `inherit`
    near 1 and `new` near 0, turns the binomial degrees of noisy duplication into a cut-off power law. With `kill < 1`
    the network grows by `1 - kill` nodes per step on average.

    The system has the groups `nodes` and `links`, the deletion `death`, and the duplication `birth`.

    `simulate()` runs to time 4000 by default, in frames at the default spacing of its form.

    Args:
        n_nodes:
            The number of nodes.

        kill:
            The probability that the drawn node leaves at a step.

        inherit:
            The probability that the offspring inherits a link of its parent.

        parent:
            The probability that the offspring joins its parent.

        new:
            The probability that the offspring joins a node its parent does not join.

        density:
            The link probability of the initial Erdős-Rényi graph.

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
        - Jensen 2023
        - Sole et al. 2002

    Examples:
        >>> from skcomplex.systems.mathematics.networks import DuplicationDeletionSystem
        >>> trajectory = DuplicationDeletionSystem(n_nodes=30, random_state=0).prepare().simulate(horizon=20)
        >>> len(trajectory.get_network(-1).nodes)
        30
    """

    _horizon = 4000

    _topics = ('network', 'duplication', 'deletion', 'evolution', 'protein interaction network', 'connectance')

    def __init__(
        self,
        *,
        n_nodes: int = 100,
        kill: float = 1.0,
        inherit: float = 0.5,
        parent: float = 0.5,
        new: float = 0.01,
        density: float = 0.05,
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
        self.kill = kill
        self.inherit = inherit
        self.parent = parent
        self.new = new
        self.density = density

    def _build_system(self) -> System:
        """Return the steady-state duplication-deletion network of Jensen."""
        graph = nx.gnp_random_graph(self.n_nodes, self.density, seed=check_random_state(self.random_state))
        death = Interaction(
            'death',
            roles={'target': 'nodes'},
            params={'kill': self.kill},
            laws=lambda s: [UpdateLaw(None, s.kill, request='remove-node', request_params={'one': True})],
        )
        birth = Interaction(
            'birth',
            roles={'target': 'nodes'},
            params={'new': self.new},
            laws=lambda s: [
                UpdateLaw(
                    None,
                    1,
                    request='duplicate-node',
                    request_params={
                        'one': True,
                        'inherit': self.inherit,
                        'parent': self.parent,
                        'independent': True,
                        'toward': lambda node: s.new,
                    },
                ),
            ],
        )
        space = NetworkSpace(graph)
        nodes = DuplicatingNodeElement('nodes', space=space)
        edges = Element('links', space=space, on='edges')
        degree = Interaction(
            'degree',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(s.target.degree, neighbors(1))],
        )
        return System(
            self.label,
            elements=[nodes, edges],
            interactions=[death, birth, degree],
            space=space,
        )
