"""
# Quenched mean-field SIS

Every node of a scale-free network carries its own probability of being infected. Above the epidemic threshold, the
inverse of the largest eigenvalue of the adjacency matrix, the infection settles at an endemic state where the hubs are
almost surely infected and the poorly connected nodes rarely are.
"""

# %%
# The example builds `QuenchedMeanFieldSISSystem` on its default Barabási-Albert network of 300 nodes, with a spreading
# rate twice the threshold. The observer saves every frame with the default blueprint, whose primary view is the network
# colored by the infection probability of every node.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.general.dynamics import NetworkDynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import neighbors
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class QuenchedMeanFieldSISSystem(NetworkDynamicalSystem):
    """The SIS epidemic on a fixed network in quenched mean field.

    It has one infection probability per node.

    The infection persists above the threshold `lam_c = 1 / Lambda`, the inverse of the largest eigenvalue of the
    adjacency matrix, and dies out below it. On scale-free networks the hubs keep it alive at small `lam`. The system
    has the probabilities `nodes.p` of the group `nodes` on the nodes of the network.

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
    """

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

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'lam': self.lam,
        }

    def _get_equations(self) -> Equations:
        """Return the recovery of every node and its infection by its neighbours."""

        def infection(s: SimpleNamespace) -> Expression:
            p = s.get_value('nodes.p')
            return -p + s.get_value('lam') * (1 - p) * neighbors(s.get_value('nodes.other').p)

        return {'p': infection}


SYSTEM = 'quenched_mean_field_sis'

graph = QuenchedMeanFieldSISSystem(random_state=1).prepare().system_.components[0].space.graph
threshold = 1 / max(np.linalg.eigvalsh(nx.to_numpy_array(graph)))
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    QuenchedMeanFieldSISSystem(lam=2 * threshold, random_state=1)
    .prepare()
    .simulate(horizon=np.arange(81) * 0.5, observers=[observer])
)

# %%
# Infection probability by degree
# -------------------------------
# At the endemic state `p_i = lam s_i / (1 + lam s_i)` with `s_i = sum_j A_ij p_j`, so the probability rises with the
# degree. Every node should fall on that relation, and a run below the threshold should die out.

final = trajectory.get_values('nodes.p')[-1]
adjacency = nx.to_numpy_array(graph)
pressure = 2 * threshold * adjacency @ final
below = (
    QuenchedMeanFieldSISSystem(lam=0.5 * threshold, random_state=1)
    .prepare()
    .simulate(horizon=np.arange(81) * 0.5)
    .get_values('nodes.p')[-1]
)
degrees = adjacency.sum(axis=1)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(degrees, final, 'o', alpha=0.6, label='simulated')
order = np.argsort(degrees)
ax.plot(degrees[order], (pressure / (1 + pressure))[order], '--', color='black', label='stationary relation')
ax.set_xscale('log')
ax.set_xlabel('degree')
ax.set_ylabel('infection probability p_i')
ax.set_title(f'Endemic above 1/Lambda = {threshold:.3f}; below it max p = {below.max():.1e}')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the infection dies out below the inverse of the largest
# adjacency eigenvalue and persists above it.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, dt):
    """Return the trajectory of a system run with its tuned solver and a fixed seed."""
    params = system.get_params(deep=False)
    if 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=1)
    return system.prepare().simulate(_frames(until, dt))


check_system(QuenchedMeanFieldSISSystem(lam=2 * threshold, random_state=1))
assert '\nReferences:\n' in str(QuenchedMeanFieldSISSystem.__doc__)
graph = QuenchedMeanFieldSISSystem(random_state=1).prepare().system_.components[0].space.graph
threshold = 1 / max(np.linalg.eigvalsh(nx.to_numpy_array(graph)))
below = _run(QuenchedMeanFieldSISSystem(lam=0.5 * threshold, random_state=1), 40, 0.5).get_values('nodes.p')[-1]
above = _run(QuenchedMeanFieldSISSystem(lam=2 * threshold, random_state=1), 40, 0.5).get_values('nodes.p')[-1]
assert below.max() < 1e-6
assert above.mean() > 0.1
