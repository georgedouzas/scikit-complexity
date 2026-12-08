"""Epidemiology systems on networks.

They cover quenched mean field, adaptive rewiring, and activity-driven temporal networks.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, JumpLaw, UpdateLaw
from ....core.components.laws.utils import draw, neighbors, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ...general.dynamics import NetworkDynamicalSystem
from ...general.dynamics.types import Equations
from ..common.networks import HostElement, SpreadingInteraction

COMPARTMENTS = ('sir', 'sis')
REMOVED = 2.0
DEFAULT_HOSTS = 200
DEFAULT_DEGREE = 6.0


class AdaptiveHostElement(HostElement):
    """Host of an adaptive network, drawn by whether it is infected."""

    _visual = ('sites', {'states': ['i'], 'low': 0, 'high': 1})


class ContactEdgeElement(Element):
    """Contact between two hosts, hidden from the drawing."""

    _visual = ('sites', {'states': []})


class ActiveHostElement(Element):
    """Node of an activity-driven network, susceptible or infected, in discrete time.

    The node is susceptible at `i = 0` and infected at `i = 1`.

    One interaction recovers an infected node with its probability `mu` in a step, and another infects a susceptible
    node with its probability `lam` by every infected neighbour along the edges of the previous step. A third,
    `ActivityFiringInteraction`, joins the node to other nodes with the probability of its activity.

    Args:
        label:
            The label of the node or of the group of nodes.

        i:
            Whether the node is infected.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ActiveHostElement
        >>> ActiveHostElement('node').i
        0.0
    """

    _visual = ('sites', {'states': ['i'], 'low': 0, 'high': 1})

    def __init__(
        self,
        label: str,
        *,
        i: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.i = i


class ActivityFiringInteraction(Interaction):
    """Firing of the nodes of an activity-driven network, each with the probability of its activity.

    A node that fires joins `m` random nodes by edges of the step. The activity `a` differs from node to node, one
    value per node of the group `nodes` binds.

    Args:
        label:
            The label of the interaction.

        nodes:
            The path of the group of nodes.

        a:
            The activity of every node, the probability that it fires at a step, or one value for every node.

        m:
            The number of edges a node that fires creates.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ActivityFiringInteraction
        >>> ActivityFiringInteraction('firing', nodes='hosts', a=0.2, m=3).m
        3
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        nodes: Role,
        a: Annotated[npt.ArrayLike, PerMember('nodes'), RealSet.closed(0, 1)] = 0.1,
        m: int = 2,
    ) -> None:
        super().__init__(label)
        self.nodes = nodes
        self.a = a
        self.m = m

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the new edges of a node that fires at a step with the probability of its activity.

        Args:
            context:
                The namespace of the nodes and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(None, context.a, request='add-edge', request_params={'edges': self.m})]


class ContactHostElement(Element):
    """Host on a node of a contact network, susceptible, infected, or removed.

    The host is susceptible at `state = 0`, infected at `state = 1`, and removed at `state = 2`.

    Args:
        label:
            The label of the host or of the group of hosts.

        state:
            The compartment of the host, one per host or shared.

        space:
            The network whose nodes hold one host each, or `None` for one host.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ContactHostElement
        >>> ContactHostElement('hosts', state=1.0).state
        1.0
    """

    _visual = ('sites', {'states': ['state'], 'low': 0, 'high': 2})

    def __init__(
        self,
        label: str,
        *,
        state: Annotated[float | Array, RealSet.closed(0, 2)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.state = state


class QuenchedMeanFieldSISSystem(NetworkDynamicalSystem):
    """The SIS epidemic on a fixed network in quenched mean field.

    It has one infection probability per node.

    The infection persists above the threshold `lam_c = 1 / Lambda`, the inverse of the largest eigenvalue of the
    adjacency matrix, and dies out below it. On scale-free networks the hubs keep it alive at small `lam`. The system
    has the probabilities `nodes.p` of the group `nodes` on the nodes of the network.

    `simulate()` runs to time 40 in frames 0.2 apart by default.

    Args:
        graph:
            The network, or `None` for a Barabási-Albert network of `n` nodes with `m` edges per new node.

        n_nodes:
            The number of nodes of the default network.

        m:
            The number of edges of every new node of the default network.

        lam:
            The spreading rate, the ratio of the infection rate per edge and the recovery rate.

        p:
            The initial probability that every node is infected.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the default network.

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
        - Pastor-Satorras et al. 2015
        - Wang et al. 2003

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.biology.epidemiology import QuenchedMeanFieldSISSystem
        >>> system = QuenchedMeanFieldSISSystem(graph=nx.cycle_graph(10), random_state=1)
        >>> system.prepare().simulate(horizon=0.0).get_values('nodes.p').shape
        (1, 10)
    """

    _horizon = np.arange(201) * 0.2

    _topics = ('network', 'quenched mean field', 'ode', 'epidemic threshold', 'spectral radius')

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        n_nodes: int = 300,
        m: int = 3,
        lam: float = 0.2,
        p: float = 0.05,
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
            element='nodes',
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
        self.n_nodes = n_nodes
        self.m = m
        self.lam = lam
        self.p = p

    def _get_graph(self) -> nx.Graph:
        """Return the graph, a Barabási-Albert network of `n` nodes by default."""
        return (
            self.graph
            if self.graph is not None
            else nx.barabasi_albert_graph(self.n_nodes, self.m, seed=self.random_state)
        )

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'p': self.p,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'lam': self.lam,
        }

    def _get_equations(self) -> Equations:
        """Return the recovery of every node and its infection by its neighbours."""
        return {'p': lambda s: -s.target.p + s.lam * (1 - s.target.p) * neighbors(s.target.other.p)}


class AdaptiveSISSystem(BaseSystem):
    """The SIS epidemic where susceptible nodes cut their edges to infected neighbours.

    Every edge between a susceptible and an infected node is rewired at rate `w`: the susceptible end keeps it and joins
    it to another susceptible node. Rewiring isolates the infected nodes and raises the epidemic threshold above its
    value on the fixed network, while the susceptible nodes cluster. The system has the states `hosts.i` of the variable
    group `hosts` on the nodes and the variable group `contacts` on the edges.

    `simulate()` runs to time 30 in frames 0.25 apart by default.

    Args:
        n_nodes:
            The number of nodes.

        k:
            The mean degree of the initial Erdős-Rényi network.

        beta:
            The infection rate per edge to an infected neighbour.

        gamma:
            The recovery rate.

        w:
            The rewiring rate of an edge between a susceptible and an infected node.

        infected:
            The initial share of infected nodes.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network and of the initial infections.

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
        - Gross, Dommar D'Lima, and Blasius 2006
        - Thurner et al. 2018
        - Pastor-Satorras et al. 2015

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import AdaptiveSISSystem
        >>> [component.label for component in AdaptiveSISSystem(n_nodes=20, random_state=1).prepare().system_.elements]
        ['hosts', 'contacts']
    """

    _horizon = np.arange(121) * 0.25

    _topics = ('network', 'adaptive network', 'rewiring', 'jumps', 'epidemic threshold')

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        n_nodes: int = 200,
        k: float = 6.0,
        beta: float = 0.4,
        gamma: float = 1.0,
        w: float = 1.0,
        infected: float = 0.2,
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
        self.k = k
        self.beta = beta
        self.gamma = gamma
        self.w = w
        self.infected = infected

    @staticmethod
    def _get_susceptible(node: SimpleNamespace) -> object:
        """Return the weight of a candidate new end of an edge.

        The weight is 1 for a susceptible node and 0 otherwise.
        """
        return 1 - node.i

    def _get_rewiring(self, keep: str) -> Interaction:
        """Return the rewiring of edges from a susceptible end `keep` to an infected end."""
        other = 'target' if keep == 'source' else 'source'

        def rewire(edge: SimpleNamespace) -> list[BaseLaw]:
            """Return the rewiring of the edge at the rate of its susceptible end.

            The susceptible end rewires the edge away from the infected end.
            """
            kept, left = getattr(edge, keep), getattr(edge, other)
            request = {'toward': self._get_susceptible, 'keep': keep}
            return [JumpLaw(edge.w * (1 - kept.i) * left.i, request='rewire', request_params=request)]

        return Interaction(
            f'rewiring_{keep}',
            roles={'nodes': 'hosts'},
            laws=rewire,
            along='edges',
            params={'w': self.w},
        )

    @staticmethod
    def _get_random_network(n: int, k: float, seed: int | np.random.Generator | None) -> NetworkSpace:
        """Return an Erdős-Rényi network of `n` nodes with mean degree `k`."""
        return NetworkSpace(nx.gnp_random_graph(n, k / (n - 1), seed=seed))

    def _build_system(self) -> System:
        """Return the system of the SIS epidemic on a network."""
        space = self._get_random_network(self.n_nodes, self.k, self.random_state)
        initial = (check_random_state(self.random_state).random(self.n_nodes) < self.infected).astype(float)
        hosts = AdaptiveHostElement('hosts', i=initial, space=space)
        contacts = ContactEdgeElement('contacts', space=space, on='edges')
        spreading = SpreadingInteraction('spreading', target='hosts', state='i', beta=self.beta, gamma=self.gamma)
        return System(
            self.label,
            elements=[hosts, contacts],
            interactions=[spreading, self._get_rewiring('source'), self._get_rewiring('target')],
        )


class ActivityDrivenEpidemicsSystem(BaseSystem):
    """SIS spreading on an activity-driven temporal network, whose edges last one step.

    At every step every node fires with probability its activity, drawn from `a^-exponent` above `least`, and joins `m`
    random nodes. The infection travels along the edges of a step, which disappear at the next step, so it spreads only
    when `lam / mu` exceeds a threshold set by the moments of the activity, `2 <a> / (m (<a> + sqrt(<a^2>)))` in the
    limit of small probabilities, and not by the degrees of the network aggregated over time. The system has the states
    `hosts.i` of the group `hosts` on the nodes, the activities `firing.a`, one per node, and the variable group
    `contacts` on the edges of every step.

    `simulate()` runs to time 150 in frames 1 apart by default.

    Args:
        n_nodes:
            The number of nodes.

        m:
            The number of edges an active node creates.

        exponent:
            The exponent of the power-law distribution of activities.

        least:
            The smallest activity.

        lam:
            The probability of infection along one edge.

        mu:
            The probability of recovery at a step.

        infected:
            The initial share of infected nodes.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the activities and the initial infections.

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
        - Perra et al. 2012
        - Pastor-Satorras et al. 2015

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ActivityDrivenEpidemicsSystem
        >>> system = ActivityDrivenEpidemicsSystem(n_nodes=10, random_state=0).prepare().system_
        >>> float(system.get_params()['firing__a'].min()) >= 0.01
        True
    """

    _horizon = np.arange(151.0)

    _topics = ('temporal network', 'activity-driven', 'stochastic map', 'epidemic threshold')

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        n_nodes: int = 500,
        m: int = 2,
        exponent: float = 2.2,
        least: float = 0.01,
        lam: float = 0.9,
        mu: float = 0.1,
        infected: float = 0.05,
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
        self.m = m
        self.exponent = exponent
        self.least = least
        self.lam = lam
        self.mu = mu
        self.infected = infected

    @staticmethod
    def _get_expiry(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the removal of every edge at the next step."""
        return [UpdateLaw(None, 1, request='remove-edge')]

    @staticmethod
    def _get_infection(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the infection of a node by at least one infected neighbour along its edges."""
        i = s.target.i
        probability = 1 - (1 - s.lam) ** neighbors(s.target.other.i)
        moves = draw('transition_infection', 'uniform') < probability
        return [UpdateLaw(i, where(i == 0, where(moves, 1, 0), i), source=0)]

    @staticmethod
    def _get_recovery(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the recovery of an infected node with probability `mu` in a step."""
        i = s.target.i
        moves = draw('transition_recovery', 'uniform') < s.mu
        return [UpdateLaw(i, where(i == 1, where(moves, 0, 1), i), source=1)]

    def _build_system(self) -> System:
        """Return the system of SIS spreading on an activity-driven temporal network."""
        rng = check_random_state(self.random_state)
        activities = np.minimum(self.least * (1 - rng.random(self.n_nodes)) ** (-1 / (self.exponent - 1)), 1.0)
        initial = (rng.random(self.n_nodes) < self.infected).astype(float)
        space = NetworkSpace(nx.empty_graph(self.n_nodes))
        hosts = ActiveHostElement('hosts', i=initial, space=space)
        contacts = ContactEdgeElement('contacts', space=space, on='edges')
        return System(
            self.label,
            elements=[hosts, contacts],
            interactions=[
                ActivityFiringInteraction('firing', nodes='hosts', a=activities, m=self.m),
                Interaction('expiry', roles={'nodes': 'hosts'}, laws=self._get_expiry, along='edges'),
                Interaction(
                    'infection',
                    roles={'target': 'hosts'},
                    laws=self._get_infection,
                    params={'lam': self.lam},
                ),
                Interaction('recovery', roles={'target': 'hosts'}, laws=self._get_recovery, params={'mu': self.mu}),
            ],
        )


class ContactNetworkEpidemicSystem(BaseSystem):
    """The SIR or SIS epidemic of one host per node of a given network.

    A susceptible host is infected at the rate `beta` per infected neighbour, and an infected host recovers at the rate
    `gamma`, removed for good under `'sir'` and susceptible again under `'sis'`. Every infection and recovery is a jump
    at its rate, so the epidemic runs in continuous time, the exact individual process on the network. On a large
    network an SIR outbreak infects the share of the hosts that bond percolation gives for the transmissibility
    `T = beta / (beta + gamma)`, and an SIS epidemic above its threshold settles at an endemic share of infected hosts.
    The system has the states `hosts.state` of the group `hosts` on the nodes, 0 for susceptible, 1 for infected, and
    2 for removed, so the start data `prepare({'hosts.state': x0})` starts it from chosen infected nodes.

    `simulate()` runs to time 30 in frames 0.25 apart by default.

    Args:
        graph:
            The NetworkX graph, or `None` for an Erdős-Rényi graph of 200 nodes and mean degree 6.

        compartments:
            `'sir'` for hosts that are removed after they recover, or `'sis'` for hosts that become susceptible again.

        beta:
            The infection rate per infected neighbour.

        gamma:
            The recovery rate.

        infected:
            The share of hosts drawn infected when the system is prepared.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the default graph and of the initial infections.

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
            The compartments are unknown.

    References:
        - Pastor-Satorras et al. 2015
        - Newman 2002
        - Datseris and Parlitz 2022

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.biology.epidemiology import ContactNetworkEpidemicSystem
        >>> system = ContactNetworkEpidemicSystem(
        ...     graph=nx.path_graph(5), gamma=0.0, random_state=0).prepare()
        >>> start = [1.0, 0.0, 0.0, 0.0, 0.0]
        >>> trajectory = system.prepare({'hosts.state': start}).simulate(horizon=50.0)
        >>> trajectory.get_values('hosts.state')[-1].tolist()
        [1.0, 1.0, 1.0, 1.0, 1.0]
    """

    _horizon = np.arange(121) * 0.25

    _topics = ('network', 'sir', 'sis', 'jumps', 'epidemic threshold')

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        compartments: str = 'sir',
        beta: float = 0.5,
        gamma: float = 1.0,
        infected: float = 0.05,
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
        self.compartments = compartments
        self.beta = beta
        self.gamma = gamma
        self.infected = infected

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.compartments not in COMPARTMENTS:
            error_msg = (
                f'ContactNetworkEpidemicSystem {self.label!r}: unknown compartments {self.compartments!r}. Use one '
                f'of {", ".join(COMPARTMENTS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the epidemic on the network.

        Returns:
            system:
                The system of the epidemic on the network.

        Raises:
            ValidationError:
                The compartments are unknown.
        """
        space = (
            AdaptiveSISSystem._get_random_network(DEFAULT_HOSTS, DEFAULT_DEGREE, self.random_state)
            if self.graph is None
            else NetworkSpace(self.graph)
        )
        size = space.graph.number_of_nodes()
        initial = (check_random_state(self.random_state).random(size) < self.infected).astype(float)
        spreading = SpreadingInteraction(
            'spreading',
            target='hosts',
            state='state',
            beta=self.beta,
            gamma=self.gamma,
            removed=REMOVED if self.compartments == 'sir' else None,
        )
        return System(
            self.label,
            elements=[ContactHostElement('hosts', state=initial, space=space)],
            interactions=[spreading],
        )
