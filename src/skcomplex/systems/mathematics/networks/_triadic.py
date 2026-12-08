"""Triadic percolation.

Regulating nodes switch the links of a network on and off from the giant component.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import components, draw, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.networks import RegulatedNodeElement


class RegulatedLinkElement(Element):
    """Link of a network with triadic regulation.

    The link has its activity and the sign of its regulating node.

    Args:
        label:
            The label of the link group.

        active:
            1 when the link is active, and 0 otherwise.

        sign:
            1 when the regulating node lets the link be active while the node is active, and -1 when it lets it be
            active while the node is inactive.

        space:
            The network whose links hold one member each, or `None` for one link.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import RegulatedLinkElement
        >>> RegulatedLinkElement('links', sign=-1).sign
        -1
    """

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        sign: Annotated[object, FiniteEnumeratedSet([-1, 1])] = 1,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space, on='edges' if space is not None else None)
        self.active = active
        self.sign = sign


class GiantComponentInteraction(Interaction):
    """Activity of every node in its phase.

    The activity is 1 in the giant component of the active links and 0 outside it.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        nodes:
            The path of the group on the nodes, whose activity the interaction sets.

        links:
            The path of the group on the edges, whose activity selects the links of the components.

        phase:
            The phase of the step the interaction runs in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import GiantComponentInteraction
        >>> GiantComponentInteraction('percolation', nodes='nodes', links='links').links
        'links'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        nodes: Role,
        links: Role,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.nodes = nodes
        self.links = links
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the membership of the giant component of the active links.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        giant = components(context.links.active, kind='giant')
        self.laws_: list[BaseLaw] = [UpdateLaw(context.nodes.active, giant, phase=self.phase)]


class TriadicRegulationInteraction(Interaction):
    """Regulation of every link by a third node.

    The node lets the link be active with probability `p` in its phase.

    Every hyperedge `(i, j, r)` holds the two ends of the link `(i, j)` and its regulating node `r`. In every step the
    link becomes active with probability `p` when a positive regulator is active or a negative regulator is inactive,
    and inactive otherwise. The laws run once for every hyperedge and change the link on the edge `(i, j)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        among:
            The path of the group on the nodes, whose activity the regulators read.

        along:
            `'hyperedges'`, the hyperedges of the network the regulation runs along.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

        p:
            The probability that a link the regulation allows is active.

        phase:
            The phase of the step the regulation runs in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import TriadicRegulationInteraction
        >>> TriadicRegulationInteraction('regulation', among='nodes').along
        'hyperedges'
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role = 'nodes',
        along: str | None = 'hyperedges',
        along_params: dict[str, object] | None = None,
        p: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        phase: str | None = None,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.p = p
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the activity of the link from its regulating node, the third member of the hyperedge.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        regulator = s.others[1].active
        allowed = where(s.edge.sign > 0, regulator, 1 - regulator)
        retained = draw('retained', 'bernoulli', p=s.p) * allowed
        self.laws_: list[BaseLaw] = [UpdateLaw(s.edge.active, retained, phase=self.phase)]


class TriadicPercolationSystem(BaseSystem):
    """Triadic percolation.

    Regulating nodes switch links on and off from the giant component.

    Every link of an Erdős-Rényi graph has one regulating node, drawn at random among the other nodes, which is
    negative with probability `negative` and positive otherwise. The link and its regulator form a hyperedge of size
    three. Every step is a time step of Millán et al. in two phases. In the phase `regulation` every link is active
    with probability `p` when its positive regulator is active or its negative regulator is inactive, and inactive
    otherwise. In the phase `percolation` a node is active when it belongs to the giant component of the links the
    regulation of the same step left active. All nodes and links start active.

    With the fraction `R` of nodes in the giant component, the links are active with probability `p_L = p ((1 -
    negative) R + negative (1 - R))`, and `R` follows the map `R' = S(c p_L)`, where `S(m)` solves `S = 1 - exp(-m S)`
    for the mean degree `c`. With negative regulators alone the map decreases, so above the percolation point `p = 1 /
    c` its fixed point is unstable and `R` alternates between a large and a small giant component, a cycle of period
    two. Below it the giant component vanishes. The system has the activities `nodes.active` and `links.active` and the
    signs `links.sign`.

    `simulate()` runs to time 30 in frames 1 apart by default.

    Args:
        n_nodes:
            The number of nodes.

        mean_degree:
            The mean degree of the Erdős-Rényi graph.

        p:
            The probability that a link the regulation allows is active.

        negative:
            The probability that the regulator of a link is negative.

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
        - Sun et al. 2023
        - Millán, Sun, Torres, and Bianconi 2023

    Examples:
        >>> from skcomplex.systems.mathematics.networks import TriadicPercolationSystem
        >>> trajectory = TriadicPercolationSystem(n_nodes=200, p=0.8, random_state=0).prepare().simulate(horizon=3)
        >>> giant = trajectory.get_values('nodes.active').mean(axis=1)
        >>> bool(giant[1] < 0.5 < giant[2])
        True
    """

    _horizon = np.arange(31.0)

    _topics = ('network', 'hypergraph', 'percolation', 'triadic interactions', 'period doubling')

    def __init__(
        self,
        *,
        n_nodes: int = 1000,
        mean_degree: float = 4.0,
        p: float = 0.5,
        negative: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('giant', group='nodes', variable='active'),),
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
        self.negative = negative

    @staticmethod
    def _get_regulated_links(
        graph: nx.Graph,
        negative: float,
        rng: np.random.Generator,
    ) -> tuple[list[tuple[int, int, int]], np.ndarray]:
        """Return a hyperedge of every link with a regulator drawn among the other nodes.

        The sign of every regulator is returned too.
        """
        size = graph.number_of_nodes()
        hyperedges = []
        for first, second in graph.edges:
            regulator = int(rng.integers(size - 2))
            for end in sorted((first, second)):
                regulator += int(regulator >= end)
            hyperedges.append((first, second, regulator))
        signs = np.where(rng.uniform(size=len(hyperedges)) < negative, -1, 1)
        return hyperedges, signs

    def _build_system(self) -> System:
        """Return triadic percolation, whose regulating nodes switch links from the giant component."""
        rng = check_random_state(self.random_state)
        graph = nx.gnp_random_graph(self.n_nodes, self.mean_degree / (self.n_nodes - 1), seed=rng)
        hyperedges, signs = self._get_regulated_links(graph, self.negative, rng)
        space = NetworkSpace(graph, hyperedges=hyperedges)
        nodes = RegulatedNodeElement('nodes', space=space)
        links = RegulatedLinkElement('links', sign=signs, space=space)
        interactions = [
            TriadicRegulationInteraction('regulation', among='nodes', p=self.p, phase='regulation'),
            GiantComponentInteraction('percolation', nodes='nodes', links='links', phase='percolation'),
        ]
        return System(self.label, elements=[nodes, links], interactions=interactions)
