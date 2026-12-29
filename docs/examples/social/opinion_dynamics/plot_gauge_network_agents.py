"""
# Gauge network agents

Agents on a ring relax towards the phases of their neighbours, transported through a connection on every edge. A flat
connection lets them agree. A flux of pi around the ring frustrates the loop, so a residual energy and a twist remain.
"""

# %%
# A run with a flux of pi shows the phases settling into a twist around the ring.

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
import scipy.sparse
from sage.all__sagemath_symbolics import sin

from shared.checks import check_system, expect_error
from skcomplex.analysis import cell_complex
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, CellComplexSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Period, PerMember, Role, check_random_state


class TransportedCouplingInteraction(Interaction):
    """Relaxation of agent phases towards the phases of their neighbours.

    It adds `theta_i' += K sin(theta_j - theta_i - A_ij)`. The connection `A_ij` lives on the edge of the network from
    `i` to `j`, one value per member of the group on the edges, and `A_ji = -A_ij`. The laws run once for every edge.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        group:
            The label of the group the laws read at the positions of a cell.

        links:
            The path of the group on the edges, one member per edge.

        K:
            The coupling strength.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.

        A:
            The connection of every edge along its direction.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        links: Role,
        K: float = 1.0,
        space: CellSpace | None = None,
        A: Annotated[npt.ArrayLike, PerMember('links')] = 0.0,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.links = links
        self.K = K
        self.A = A

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of both ends of an edge, reading the connection along and against its direction.

        Args:
            context:
                The namespace of the elements a binding of the roles names, with the connection `A` of the edge.
        """
        super()._prepare(context)
        source, target = context.get_value(self.group, at='source'), context.get_value(self.group, at='target')
        flow = context.get_value('K') * sin(
            target.theta - source.theta - context.get_value(f'{self.group}.A', at='edge'),
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=source.theta, rate=flow),
            DynamicLaw(target=target.theta, rate=-flow),
        ]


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
    """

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
        space = system.components[0].space.prepare()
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
        """Return the components built from the model constants."""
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
        links = Element('links', space=space.get_cells('edges'))
        coupling = TransportedCouplingInteraction('coupling', group='agents', links='links', K=self.K, A=connection)
        system = System(self.label, components=[agents, links, coupling])
        if self.observables:
            return system
        return system.set_params(observables=tuple(GaugeNetworkAgentsSystem._get_agent_observables(system)))


SYSTEM = 'gauge_network_agents'

system = GaugeNetworkAgentsSystem(flux=np.pi, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system.prepare().simulate(observers=[observer], horizon=np.arange(81) * 0.5)

# %%
# Frustration blocks agreement
# ----------------------------
# The energy of the flat ring decays to zero, and that of the frustrated ring stops at `12 (1 - cos(pi / 12))`.

fig, ax = plt.subplots(figsize=(6, 4))
for label, flux in (('flat connection', 0.0), ('flux of pi', np.pi)):
    system_system = GaugeNetworkAgentsSystem(flux=flux, random_state=0)
    run = system_system.prepare().simulate(horizon=np.arange(81) * 0.5)
    ax.semilogy(run.times, run.get_values('energy') + 1e-16, label=label)
ax.set_xlabel('time')
ax.set_ylabel('energy of the transported differences')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a flat ring agrees and a flux of pi keeps an energy, a
# twist, and a curvature.


check_system(GaugeNetworkAgentsSystem(flux=np.pi, random_state=0))

# A flat ring of 12 agents agrees with zero energy, and a flux of pi keeps an energy and a twist.
flat = GaugeNetworkAgentsSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5)
assert flat.get_values('energy')[-1] < 1e-10
assert flat.get_values('twist')[-1] < 1e-5
assert np.ptp(np.angle(np.exp(1j * flat.get_values('agents.theta')[-1]))) < 1e-5
frustrated = GaugeNetworkAgentsSystem(flux=np.pi, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5)
assert abs(frustrated.get_values('energy')[-1] - (12 * (1 - np.cos(np.pi / 12)))) <= 1e-6
assert abs(frustrated.get_values('twist')[-1] - np.pi) <= 1e-6

# Test the curvature of the connection and the Betti numbers of the ring with its one face.
for flux, curved in ((0.0, 0.0), (np.pi, 1.0)):
    system = GaugeNetworkAgentsSystem(flux=flux, random_state=0).prepare().system_
    space = system.components[1].space.space
    curvature = cell_complex(system.get_params()['coupling__A'], kind='curvature', space=space)
    assert curvature.share[0] == curved
assert cell_complex(None, kind='betti', space=space).betti == (1, 0, 0)

# A flux on a tree raises an error, and that connections on a given graph are taken as they are.
with expect_error(ValidationError, 'needs a loop'):
    GaugeNetworkAgentsSystem(flux=1.0, graph=nx.path_graph(4), random_state=0).prepare()
system = GaugeNetworkAgentsSystem(graph=nx.path_graph(3), connections=[0.5, -0.5], random_state=0).prepare().system_
assert np.asarray(system.get_params()['coupling__A']).tolist() == [0.5, -0.5]
