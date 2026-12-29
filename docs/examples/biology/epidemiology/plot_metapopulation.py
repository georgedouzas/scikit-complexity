"""
# Metapopulation SIR

An epidemic that starts in one city of a network spreads to the others with the travellers: the hubs, with many
connections, are reached first, and the less connected cities peak later, one wave after another.
"""

# %%
# The example builds `MetapopulationSystem` on a Barabási-Albert network of 30 cities, with the infection
# starting in the first. The observer saves every day with the default blueprint, whose primary view is the time series
# of the subpopulations.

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
from skcomplex.components.laws.utils import laplacian
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable, check_random_state

MIN_NODES = 3


class MetapopulationSystem(NetworkDynamicalSystem):
    """SIR epidemics in subpopulations at the nodes of a network.

    Individuals who travel link the subpopulations.

    The infection starts in the first node and spreads to the others with the travellers. The total number of
    individuals stays constant. The system has the compartments `cities.S`, `cities.I`, and `cities.R`, one value per
    node.

    Args:
        graph:
            The NetworkX graph, or `None` for a Barabási-Albert graph of `n_nodes` nodes drawn from `random_state`.

        n_nodes:
            The number of nodes of the Barabási-Albert graph drawn when no graph is given.

        population:
            The initial number of individuals of every node.

        infected:
            The initial number of infected individuals in the first node.

        beta:
            The infection rate.

        gamma:
            The recovery rate.

        D:
            The rate at which an individual hops along one edge.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Colizza, Pastor-Satorras, and Vespignani 2007
        - Pastor-Satorras et al. 2015
    """

    _topics = ('network', 'metapopulation', 'reaction-diffusion', 'ode', 'field')

    def __init__(
        self,
        *,
        graph: object = None,
        n_nodes: int = 30,
        population: float = 1000.0,
        infected: float = 10.0,
        beta: float = 0.3,
        gamma: float = 0.1,
        D: float = 0.01,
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
            element='cities',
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
        self.population = population
        self.infected = infected
        self.beta = beta
        self.gamma = gamma
        self.D = D

    def _check(self) -> None:
        """Raise an error for a number of nodes the Barabási-Albert graph cannot take.

        Raises:
            ValidationError:
                No graph is given and the number of nodes is below 3.
        """
        super()._check()
        if self.graph is None and (not isinstance(self.n_nodes, int) or self.n_nodes < MIN_NODES):
            error_msg = (
                f'{type(self).__name__} {self.label!r}: n_nodes is {self.n_nodes!r}. Give an integer of at least 3.'
            )
            raise ValidationError(error_msg)

    def _get_graph(self) -> nx.Graph:
        """Return the given graph, or a Barabási-Albert graph of `n_nodes` nodes drawn from the random state."""
        if self.graph is None:
            return nx.barabasi_albert_graph(self.n_nodes, 2, seed=check_random_state(self.random_state))
        graph: nx.Graph = self.graph
        return graph

    def _get_states(self) -> dict[str, object]:
        """Return the compartments, the infected ones in the first node."""
        size = self.n_nodes if self.graph is None else nx.number_of_nodes(self.graph)
        sick = np.zeros(size)
        sick[0] = self.infected
        return {'S': np.full(size, self.population) - sick, 'I': sick, 'R': np.zeros(size)}

    def _get_constants(self) -> dict[str, object]:
        """Return the rates."""
        return {'beta': self.beta, 'gamma': self.gamma, 'D': self.D}

    def _get_equations(self) -> Equations:
        """Return the infections, recoveries, and hops of every node."""
        return {
            'S': lambda s: -self._get_infections(s) + s.get_value('D') * laplacian(s.get_value('cities.S')),
            'I': lambda s: (
                self._get_infections(s)
                - s.get_value('gamma') * s.get_value('cities.I')
                + s.get_value('D') * laplacian(s.get_value('cities.I'))
            ),
            'R': lambda s: s.get_value('gamma') * s.get_value('cities.I')
            + s.get_value('D') * laplacian(s.get_value('cities.R')),
        }

    @staticmethod
    def _get_infections(s: SimpleNamespace) -> Expression:
        """Return the new infections per unit time of a node."""
        susceptible, infected, recovered = (s.get_value(f'cities.{name}') for name in ('S', 'I', 'R'))
        return s.get_value('beta') * susceptible * infected / (susceptible + infected + recovered)


SYSTEM = 'metapopulation'

graph = nx.barabasi_albert_graph(30, 2, seed=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = MetapopulationSystem(graph=graph).prepare().simulate(horizon=np.arange(151), observers=[observer])

# %%
# Arrival time against distance
# -----------------------------
# The infection hops one edge at a time, so the day each city reaches its epidemic peak should grow with its distance
# on the network from the first city.

infected = trajectory.get_values('cities.I')
peaks = trajectory.times[np.argmax(infected, axis=0)]
distance = nx.single_source_shortest_path_length(graph, 0)
hops = np.array([distance[node] for node in range(graph.number_of_nodes())])
fig, (curves, arrival) = plt.subplots(1, 2, figsize=(11, 4))
curves.plot(trajectory.times, infected, linewidth=0.8)
curves.set_xlabel('day')
curves.set_ylabel('infected per city')
curves.set_title('Waves spread from city to city')
arrival.plot(hops + np.random.default_rng(0).uniform(-0.1, 0.1, hops.size), peaks, 'o')
arrival.set_xlabel('distance from the first city (edges)')
arrival.set_ylabel('day of the epidemic peak')
arrival.set_title('Farther cities peak later')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and travellers conserve the population and carry the epidemic
# to every node.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, random_state=None):
    """Return the trajectory of a system run until a time, seeded when it holds no seed of its own."""
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


check_system(MetapopulationSystem(graph=graph))
run = _run_until(MetapopulationSystem(graph=nx.path_graph(5), D=0.05, random_state=0), 200, dt=1.0)
totals = run.get_values('cities.S') + run.get_values('cities.I') + run.get_values('cities.R')
np.testing.assert_allclose(totals.sum(axis=1), 5000.0, rtol=1e-6)
assert run.get_values('cities.R')[-1].min() > 100
assert '\nReferences:\n' in str(MetapopulationSystem.__doc__)
