"""
# Diffusion on a network

A unit mass placed on one node of Zachary's karate club leaks along the links: it floods the neighbours of the source
first, reaches the far side of the club last, and relaxes to the same share `1 / n` on every node at a rate set by the
smallest nonzero eigenvalue of the graph Laplacian.
"""

# %%
# The mass starts on node 0 and diffuses with `D = 1` for 0.6 time units. The default blueprint colors the nodes of the
# club by their content, from the emptiest (dark) to the fullest (yellow) node of every frame.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import NetworkDynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import laplacian
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class NetworkDiffusionSystem(NetworkDynamicalSystem):
    """Diffusion on a network, `du_i/dt = D Σ_j A_ij (u_j - u_i)`.

    The diffusion spreads a unit mass to every node.

    The total is conserved, and on a connected graph the content of every node tends to `1 / n`. The system has the
    contents `nodes.u`. The frames come every `dt = 0.1` units of time by default, so a frame index is not a time, and
    `trajectory.times` gives the time of every frame.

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
    """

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

    def _get_constants(self) -> dict[str, object]:
        """Return the diffusion constant."""
        return {'D': self.D}

    def _get_equations(self) -> Equations:
        """Return the diffusion `D L u` of the content by the graph Laplacian."""
        label = self._get_element_label()
        return {'u': lambda s: s.get_value('D') * laplacian(s.get_value(f'{label}.u'))}


SYSTEM = 'network_diffusion'

graph = nx.karate_club_graph()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = NetworkDiffusionSystem(graph=graph).prepare().simulate(observers=[observer], horizon=np.arange(61) * 0.01)
contents = trajectory.get_values('nodes.u')

# %%
# Relaxation to the uniform state
# -------------------------------
# The total mass should stay 1, and the distance of the contents from the uniform share `1 / n` should decay at long
# times as `exp(-D λ2 t)`, with `λ2` the algebraic connectivity of the club, the smallest nonzero eigenvalue of its
# Laplacian.

run = NetworkDiffusionSystem(graph=graph).prepare().simulate(horizon=np.arange(201) * 0.1)
distance = np.linalg.norm(run.get_values('nodes.u') - 1 / graph.number_of_nodes(), axis=1)
connectivity = nx.algebraic_connectivity(graph, weight=None, seed=0)
fig, (decay, by_distance) = plt.subplots(1, 2, figsize=(11, 4))
decay.semilogy(run.times, distance, label='simulated')
decay.semilogy(run.times, distance[50] * np.exp(-connectivity * (run.times - 5)), 'k--', label=r'$e^{-\lambda_2 t}$')
decay.set_xlabel('time')
decay.set_ylabel('distance from 1/n')
decay.set_title(
    f'Relaxation at λ2 = {connectivity:.3f}; mass drift {np.ptp(run.get_values("nodes.u").sum(axis=1)):.0e}',
)
decay.legend()
hops = nx.single_source_shortest_path_length(graph, 0)
for hop in sorted(set(hops.values())):
    members = [node for node, length in hops.items() if length == hop]
    by_distance.semilogy(trajectory.times, contents[:, members].mean(axis=1), label=f'{hop} links from the source')
by_distance.set_xlabel('time')
by_distance.set_ylabel('mean content')
by_distance.set_title('Nodes farther away fill later')
by_distance.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and diffusion on a connected network conserves the total and
# tends to the uniform content.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(NetworkDiffusionSystem(graph=nx.karate_club_graph()))

# Check that diffusion on a connected network conserves the total and tends to the uniform content.
contents = _run(NetworkDiffusionSystem(), 40, dt=1.0).get_values('nodes.u')
np.testing.assert_allclose(contents.sum(axis=1), 1.0, atol=1e-6)
np.testing.assert_allclose(contents[-1], 1 / 34, atol=1e-4)
