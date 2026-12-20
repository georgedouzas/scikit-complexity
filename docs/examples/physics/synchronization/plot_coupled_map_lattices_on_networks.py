"""
# Coupled map lattices on networks

Chaotic logistic maps on the nodes of a random network, each pulled towards the mean of its neighbours, fall onto one
chaotic orbit when the coupling is strong: the nodes take one color that keeps changing from step to step.
"""

# %%
# A hundred maps `f(x) = 4 x (1 - x)` sit on an Erdős-Rényi network of mean degree 20 with the coupling
# `epsilon = 0.9`, and start from random states. The blueprint shows the network colored by state, which becomes
# uniform once the maps synchronize, with the variance of the states over the nodes below it.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import neighbors
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

GRAPHS = ('watts_strogatz', 'erdos_renyi', 'barabasi_albert')


MIN_NODES = 2


class LogisticNodeElement(Element):
    """Logistic maps on the nodes of a network, with their values.

    `LogisticCouplingInteraction` iterates `x_i(t + 1) = (1 - epsilon) f(x_i) + epsilon mean_j f(x_j)`, where the map
    `f(x) = r x (1 - x)` of the node mixes with the mean of the maps of its neighbours `j` on the network.

    Args:
        label:
            The label of the maps.

        x:
            The initial value, or one value per node.

        space:
            The network or lattice with one map on every node, or `None` for one map.
    """

    _visual = ('sites', {'states': ['x'], 'low': 0.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.5,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


class LogisticCouplingInteraction(Interaction):
    """Coupled logistic maps.

    The maps follow `x_i(t + 1) = (1 - epsilon) f(x_i) + epsilon mean_j f(x_j)` with `f(x) = r x (1 - x)`.

    The map of every node mixes with the mean of the maps of its neighbours `j` on its lattice or network, with the
    growth rate `r` and the weight `epsilon` of the neighbours. A node with no neighbours keeps `(1 - epsilon) f(x_i)`.
    It is the map form of coupling, as for populations on islands that exchange migrants or chaotic lasers that share
    light.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the maps, on the nodes of a lattice or network.

        state:
            The name of the state that the maps iterate.

        r:
            The growth rate of the logistic map.

        epsilon:
            The weight of the neighbours.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        r: float = 4.0,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.r = r
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of every node mixed with the mean map of its neighbours.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        node = context.target
        x, other = getattr(node, self.state), getattr(node.other, self.state)
        r, epsilon = context.r, context.epsilon
        neighbours = neighbors(r * other * (1 - other), kind='mean')
        self.laws_ = [UpdateLaw(x, (1 - epsilon) * (r * x * (1 - x)) + epsilon * neighbours)]


class CoupledMapLatticesOnNetworksSystem(BaseSystem):
    """Chaotic logistic maps on the nodes of a network.

    Each map is pulled towards the mean of its neighbours.

    Node `i` follows `x_i(t + 1) = (1 - epsilon) f(x_i) + (epsilon / k_i) sum_j A_ij f(x_j)` with the logistic map `f(x)
    = r x (1 - x)`, a mean over the neighbours of the network. For a coupling `epsilon` large enough against the
    Lyapunov exponent of the map and the spectral gap of the network, the maps synchronize on one chaotic orbit, and the
    variance of the states over the nodes falls to zero. Below it they stay incoherent. The system has the states
    `maps.x` and their variance over the nodes, `spread`.

    Args:
        n_nodes:
            The number of maps, the nodes of the network.

        graph:
            The generator of the network, `'watts_strogatz'`, `'erdos_renyi'`, or `'barabasi_albert'`.

        degree:
            The mean degree of the network.

        rewiring:
            The probability of rewiring every edge of the Watts-Strogatz ring.

        r:
            The parameter of the logistic map, chaotic at 4.

        epsilon:
            The coupling between 0 and 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network and the initial states.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
            The number of nodes, the graph, or the degree is invalid, named in the message.

    References:
        - Arenas et al. 2008
        - Kaneko 1989
    """

    _topics = ('synchronization', 'map', 'chaos', 'network')

    def __init__(
        self,
        *,
        n_nodes: int = 100,
        graph: str = 'erdos_renyi',
        degree: int = 20,
        rewiring: float = 0.1,
        r: float = 4.0,
        epsilon: float = 0.9,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('spread', group='maps', variable='x', kind='var'),),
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
        self.graph = graph
        self.degree = degree
        self.rewiring = rewiring
        self.r = r
        self.epsilon = epsilon

    @staticmethod
    def _get_graph(
        name: str,
        n_nodes: int,
        degree: int,
        rewiring: float,
        random_state: np.random.Generator,
    ) -> nx.Graph:
        """Return a network of a generator with a mean degree near `degree`."""
        if name == 'watts_strogatz':
            return nx.watts_strogatz_graph(n_nodes, degree, rewiring, seed=random_state)
        if name == 'erdos_renyi':
            return nx.gnp_random_graph(n_nodes, degree / (n_nodes - 1), seed=random_state)
        return nx.barabasi_albert_graph(n_nodes, max(degree // 2, 1), seed=random_state)

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The number of nodes, the graph, or the degree is invalid, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        if not isinstance(self.n_nodes, int) or self.n_nodes < MIN_NODES:
            error_msg = f'The n_nodes of {owner} is {self.n_nodes!r}. Give at least 2 nodes.'
            raise ValidationError(error_msg)
        if self.graph not in GRAPHS:
            error_msg = f'The graph of {owner} is {self.graph!r}. Use one of {", ".join(map(repr, GRAPHS))}.'
            raise ValidationError(error_msg)
        if not isinstance(self.degree, int) or not 0 < self.degree < self.n_nodes:
            error_msg = f'The degree of {owner} is {self.degree!r}. Give a positive degree below n_nodes.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of chaotic logistic maps on the nodes of a network."""
        structure, rng = check_random_state(self.random_state).spawn(2)
        graph = CoupledMapLatticesOnNetworksSystem._get_graph(
            self.graph,
            self.n_nodes,
            self.degree,
            self.rewiring,
            structure,
        )
        space = NetworkSpace(graph)
        maps = LogisticNodeElement(
            'maps',
            x=rng.uniform(0.0, 1.0, self.n_nodes),
            space=space,
        )
        coupling = LogisticCouplingInteraction('coupling', target='maps', r=self.r, epsilon=self.epsilon)
        return System(self.label, elements=[maps], interactions=[coupling])


SYSTEM = 'coupled_map_lattices_on_networks'

system = CoupledMapLatticesOnNetworksSystem(n_nodes=100, degree=20, epsilon=0.9, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='maps/x', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=60)

# %%
# Synchronization window
# ----------------------
# A perturbation of the synchronized orbit along an eigenvector of the normalized Laplacian with eigenvalue `lambda_k`
# grows by `|1 - epsilon lambda_k| e^h` per step, with the Lyapunov exponent `h = ln 2` of the map. The maps should
# synchronize exactly where `|1 - epsilon lambda_k| < 1 / 2` for every nonzero eigenvalue, the window between the dashed
# lines, and the late variance of the states should vanish inside it only.

space = system.prepare().system_.elements[0].space
eigenvalues = np.sort(nx.normalized_laplacian_spectrum(space.graph))
low, high = 0.5 / eigenvalues[1], 1.5 / eigenvalues[-1]
couplings = np.linspace(0.05, 1.0, 20)
variances = []
for coupling in couplings:
    system_system = CoupledMapLatticesOnNetworksSystem(n_nodes=100, degree=20, epsilon=coupling, random_state=0)
    run = system_system.prepare().simulate(horizon=200)
    variances.append(np.mean(np.asarray(run.get_values('spread'))[-20:]))
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(couplings, np.maximum(variances, 1e-32), 'o-', label='late variance of the states')
for bound in (low, high):
    ax.axvline(bound, linestyle='--', color='black')
ax.set_xlabel('coupling epsilon')
ax.set_ylabel('variance over the nodes')
ax.set_title('Synchronization window of logistic maps on a network')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, one step mixes the map with the mean map of the
# neighbours, an unknown graph is refused, and the maps fall onto one orbit at strong coupling only.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(CoupledMapLatticesOnNetworksSystem(n_nodes=100, degree=20, epsilon=0.9, random_state=0))
graph = nx.path_graph(3)
graph.add_node(3)
x = np.array([0.1, 0.3, 0.6, 0.2])
maps = LogisticNodeElement('maps', x=x, space=NetworkSpace(graph))
coupling = LogisticCouplingInteraction('coupling', target='maps', r=3.7, epsilon=0.3)
values = System(elements=[maps], interactions=[coupling]).prepare().simulate(horizon=1).get_values('maps.x')[-1]
f = 3.7 * x * (1 - x)
np.testing.assert_allclose(values, 0.7 * f + 0.3 * np.array([f[1], (f[0] + f[2]) / 2, f[1], 0.0]), atol=1e-12)
with expect_error(ValidationError, r"graph of CoupledMapLatticesOnNetworksSystem 'system'.*watts_strogatz"):
    CoupledMapLatticesOnNetworksSystem(n_nodes=10, graph='lattice').prepare()
for epsilon, synchronized in ((0.2, False), (0.9, True)):
    lattice = CoupledMapLatticesOnNetworksSystem(n_nodes=100, epsilon=epsilon, random_state=0)
    spread = np.asarray(lattice.prepare().simulate(_horizon(200.0, 1.0)).get_values('spread'))
    assert spread[0] > 0.05
    assert bool(spread[-10:].mean() < 1e-6) is synchronized
