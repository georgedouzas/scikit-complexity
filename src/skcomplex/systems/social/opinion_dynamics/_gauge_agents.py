"""Gauge theory of agents on a network.

It has phases on nodes, connections on edges, and frustrated loops.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
import scipy.sparse
from sage.all__sagemath_symbolics import sin

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.spaces import BaseSpace, CellComplexSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Period, PerMember, Role, check_random_state


class TransportedCouplingInteraction(Interaction):
    """Relaxation of agent phases towards the phases of their neighbours.

    It adds `theta_i' += K sin(theta_j - theta_i - A_ij)`. The connection `A_ij` lives on the edge of the network from
    `i` to `j`, one value per member of the group on the edges, and `A_ji = -A_ij`. The laws run once for every edge.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        among:
            The path of the group of agents on the nodes.

        links:
            The path of the group on the edges, one member per edge.

        K:
            The coupling strength.

        along:
            The edges the laws run on, `'edges'` for the edges of the network the agents live on.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

        A:
            The connection of every edge along its direction.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import TransportedCouplingInteraction
        >>> TransportedCouplingInteraction('coupling', among='agents', links='links', K=0.5).K
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role,
        links: Role,
        K: float = 1.0,
        along: str | None = 'edges',
        along_params: dict[str, object] | None = None,
        A: Annotated[npt.ArrayLike, PerMember('links')] = 0.0,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.links = links
        self.K = K
        self.A = A

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of both ends of an edge, reading the connection along and against its direction.

        Args:
            context:
                The namespace of the elements a binding of the roles names, with the connection `A` of the edge.
        """
        super()._prepare(context)
        source, target = context.source, context.target
        flow = context.K * sin(target.theta - source.theta - context.edge.A)
        self.laws_: list[BaseLaw] = [RateLaw(source.theta, flow), RateLaw(target.theta, -flow)]


class PhaseAgentElement(Element):
    """Agent with a phase `theta`.

    Args:
        label:
            The label of the agent or the group on the nodes.

        theta:
            The initial phase.

        space:
            The network whose nodes hold one agent each, or `None` for one agent.

    Attributes:
        default_visual_:
            How the agent is drawn by default, the `_visual` of its class.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import PhaseAgentElement
        >>> PhaseAgentElement('agent', theta=0.5).theta
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * np.pi)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.theta = theta


class GaugeNetworkAgentsSystem(BaseSystem):
    """Agent phases on the nodes of a network.

    They relax towards the transported phases of their neighbours. Agent `i` follows
    `theta_i' = K sum_j sin(theta_j - theta_i - A_ij)` over its neighbours. A connection whose oriented sum around a
    loop is not a multiple of `2 pi` frustrates the loop: the transported differences cannot all vanish, so the agents
    keep a residual energy `sum (1 - cos(theta_j - theta_i - A_ij))` and a twist around the loop. The system has the
    phases `agents.theta`, the group `links` on the edges, and the connection `coupling.A` of every edge.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

    Args:
        n_agents:
            The number of agents on a ring, when no graph is given.

        flux:
            The oriented sum of the connection around the first face of the minimum cycle basis, spread evenly over the
            edges of that face.

        K:
            The coupling strength.

        spread:
            The largest absolute initial phase.

        connections:
            The connection of every edge, in place of `flux`, or `None`.

        graph:
            The network, or `None` for a ring of `n_agents`.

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
            A flux is given on a network without faces.

    References:
        - Mihaylov and Cacciatori 2025

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import GaugeNetworkAgentsSystem
        >>> [element.label for element in GaugeNetworkAgentsSystem(
        ...     n_agents=4, random_state=0
        ... ).prepare().system_.elements]
        ['agents', 'links']
    """

    _horizon = np.arange(201) * 0.5

    _topics = ('gauge', 'opinions', 'frustration', 'network', 'cell complex')

    @staticmethod
    def _get_differences(edges: scipy.sparse.csr_array, values: Mapping[str, object]) -> Array:
        """Return the differences of the phases along the edges minus the connection.

        They are wrapped into one period around 0.
        """
        phases = np.ravel(np.asarray(values['agents.theta'], dtype=float))
        connection = np.ravel(np.asarray(values['coupling.A'], dtype=float))
        return np.angle(np.exp(1j * (edges @ phases - connection)))

    @staticmethod
    def _get_energy(edges: scipy.sparse.csr_array, t: float, values: Mapping[str, object]) -> float:
        """Return the sum over the edges of one minus the cosine of the difference.

        The difference is the transported one.
        """
        del t
        return float((1.0 - np.cos(GaugeNetworkAgentsSystem._get_differences(edges, values))).sum())

    @staticmethod
    def _get_twist(
        edges: scipy.sparse.csr_array,
        faces: scipy.sparse.csr_array,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the largest absolute oriented sum of the transported differences.

        The sums run around the faces.
        """
        del t
        return float(np.abs(faces @ GaugeNetworkAgentsSystem._get_differences(edges, values)).max(initial=0.0))

    @staticmethod
    def _get_agent_observables(system: System) -> list[Observable]:
        """Return the energy of the transported differences and their twist.

        The twist is around the faces.
        """
        space = system.elements[0].space.prepare()
        return [
            Observable('energy', function=partial(GaugeNetworkAgentsSystem._get_energy, space.incidences_[0])),
            Observable('twist', function=partial(GaugeNetworkAgentsSystem._get_twist, *space.incidences_[:2])),
        ]

    def __init__(
        self,
        *,
        n_agents: int = 12,
        flux: float = 0.0,
        K: float = 1.0,
        spread: float = 1.0,
        connections: Sequence[float] | None = None,
        graph: nx.Graph | None = None,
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
        self.n_agents = n_agents
        self.flux = flux
        self.K = K
        self.spread = spread
        self.connections = connections
        self.graph = graph

    def _get_complex(self) -> CellComplexSpace:
        """Return the prepared cell complex of the network of the agents."""
        network = nx.cycle_graph(self.n_agents) if self.graph is None else self.graph
        return CellComplexSpace(NetworkSpace(network)).prepare()

    def _check(self) -> None:
        """Raise an error for a flux on a network without a loop.

        Raises:
            ValidationError:
                The flux is not zero, no connections are given, and the network has no faces.
        """
        super()._check()
        if self.flux and self.connections is None and not self._get_complex().incidences_[1].shape[0]:
            error_msg = (
                f'A flux of {self.flux} of {type(self).__name__} needs a loop, but the network has no faces. Give a '
                'network with a cycle.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        space = self._get_complex()
        faces = space.incidences_[1]
        if self.connections is not None:
            connection = np.asarray(self.connections, dtype=float)
        elif self.flux:
            first = faces[[0], :].toarray().ravel()
            connection = self.flux * first / np.abs(first).sum()
        else:
            connection = np.zeros(faces.shape[1])
        phases = check_random_state(self.random_state).uniform(-self.spread, self.spread, space.size_)
        agents = PhaseAgentElement('agents', theta=phases, space=space)
        links = Element('links', space=space, on='edges')
        coupling = TransportedCouplingInteraction('coupling', among='agents', links='links', K=self.K, A=connection)
        system = System(self.label, elements=[agents, links], interactions=[coupling])
        if self.observables:
            return system
        return system.set_params(observables=tuple(GaugeNetworkAgentsSystem._get_agent_observables(system)))
