"""
# Adaptive SIS with rewiring

Susceptible nodes cut their edges to infected neighbours and rewire them to other susceptible nodes. The network
reorganises around the epidemic: infected nodes lose their contacts, susceptible nodes cluster, and the prevalence
stays far below its value on the same network without rewiring.
"""

# %%
# The example builds `AdaptiveSISSystem` on an Erdős-Rényi network of 200 nodes with mean degree 6, run by the Gillespie
# solver. The observer saves every frame with the default blueprint, whose primary view is the network drawn by its
# force layout, with the infected nodes bright, and its edges as they are rewired.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.biology.epidemiology_adaptive import ContactEdgeElement, get_random_network
from shared.biology.networks import EdgeDrawInteraction, HostElement, SpreadingInteraction, WeightedEdgeElement
from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, JumpLaw
from skcomplex.core.components.spaces import LatticeSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class AdaptiveHostElement(HostElement):
    """Host of an adaptive network, drawn by whether it is infected."""

    _visual = ('sites', {'states': ['i'], 'low': 0, 'high': 1})


class AdaptiveSISSystem(BaseSystem):
    """The SIS epidemic where susceptible nodes cut their edges to infected neighbours.

    Every edge between a susceptible and an infected node is rewired at rate `w`: the susceptible end keeps it and joins
    it to another susceptible node. Rewiring isolates the infected nodes and raises the epidemic threshold above its
    value on the fixed network, while the susceptible nodes cluster. The system has the states `hosts.i` of the variable
    group `hosts` on the nodes and the variable group `contacts` on the edges.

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
    """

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

    def _build_system(self) -> System:
        """Return the system of the SIS epidemic on a network."""
        space = get_random_network(self.n_nodes, self.k, self.random_state)
        initial = (check_random_state(self.random_state).random(self.n_nodes) < self.infected).astype(float)
        hosts = AdaptiveHostElement('hosts', i=initial, space=space)
        contacts = ContactEdgeElement('contacts', space=space, on='edges')
        spreading = SpreadingInteraction('spreading', target='hosts', state='i', beta=self.beta, gamma=self.gamma)
        return System(
            self.label,
            elements=[hosts, contacts],
            interactions=[spreading, self._get_rewiring('source'), self._get_rewiring('target')],
        )


SYSTEM = 'adaptive_sis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    AdaptiveSISSystem(w=1.0, random_state=1).prepare().simulate(horizon=np.arange(121) * 0.25, observers=[observer])
)

# %%
# Prevalence with and without rewiring
# ------------------------------------
# Rewiring lowers the rate of new infections, so the prevalence should fall with the rewiring rate, while the number
# of edges stays the same. The share of edges between two susceptible nodes should rise above its value without
# rewiring, the clustering of the susceptible nodes.

fig, ax = plt.subplots(figsize=(8, 4))
for w in (0.0, 1.0, 4.0):
    trajectory = AdaptiveSISSystem(w=w, random_state=1).prepare().simulate(horizon=np.arange(121) * 0.25)
    snapshot = trajectory.get_network(-1)
    infected = np.nan_to_num(trajectory.get_values('hosts.i')[-1])
    healthy = np.mean((infected[snapshot.sources] == 0) & (infected[snapshot.targets] == 0))
    label = f'w = {w}: S-S edges {healthy:.0%}'
    ax.plot(trajectory.times, np.nanmean(trajectory.get_values('hosts.i'), axis=1), label=label)
ax.set_xlabel('time')
ax.set_ylabel('prevalence')
ax.set_title('Rewiring away from infected neighbours suppresses the epidemic')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, rewiring away from infected neighbours lowers the prevalence
# and keeps the edges, and the shared network parts behave as their documentation says: the contact process has its
# threshold, recovery runs once per member, removed members return, the forms differ, bad arguments are rejected, and
# the weighted edges are drawn and drift.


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


SIDE = 20
CRITICAL = 1.65


def _states(space, spreading, initial, until, seed=0):
    """Return the states of the sites at every unit of time."""
    sites = Element('sites', values={'state': np.asarray(initial, dtype=float)}, n_members=len(initial), space=space)
    system = System(elements=[sites], interactions=[spreading], random_state=seed)
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + 1.0 / 2, 1.0))
    return trajectory.get_values('sites.state')


def _weights(noise, fresh, until=3):
    """Return the weights of the edges of a cycle at every step, under a draw with some noise."""
    graph = nx.cycle_graph(6, create_using=nx.DiGraph)
    space = NetworkSpace(graph)
    nodes = Element('nodes', space=space)
    edges = WeightedEdgeElement('edges', w=np.full(6, 5.0), fresh=fresh, space=space, on='edges')
    draw = EdgeDrawInteraction('draw', among='nodes', noise=noise)
    system = System(elements=[nodes, edges], interactions=[draw], random_state=0).prepare()
    trajectory = system.simulate(until)
    return np.asarray(trajectory.get_values('edges.w'))


check_system(AdaptiveSISSystem(w=1.0, random_state=1))
assert '\nReferences:\n' in str(AdaptiveSISSystem.__doc__)
static = _run(AdaptiveSISSystem(w=0.0, random_state=1), 30, 1.0)
adaptive = _run(AdaptiveSISSystem(w=4.0, random_state=1), 30, 1.0)
prevalence = [np.nanmean(item.get_values('hosts.i')[10:]) for item in (static, adaptive)]
assert prevalence[0] > 0.3
assert prevalence[1] < 0.5 * prevalence[0]
assert adaptive.get_network(-1).sources.size == adaptive.get_network(0).sources.size

# The spreading of the shared network parts: the contact process dies out below its critical rate and survives above.
space, active = LatticeSpace((SIDE, SIDE)), np.ones(SIDE * SIDE)
below = SpreadingInteraction('contact', target='sites', beta=0.5 * CRITICAL, gamma=1.0, form='fraction')
above = SpreadingInteraction('contact', target='sites', beta=2 * CRITICAL, gamma=1.0, form='fraction')
assert _states(space, below, active, 30.0)[-1].mean() == 0.0
assert _states(space, above, active, 30.0)[-10:].mean(axis=1).min() > 0.3

# Active members recover at the rate gamma once each, not once per edge.
spreading = SpreadingInteraction('recovery', target='sites', beta=0.0, gamma=1.0)
states = _states(LatticeSpace((SIDE, SIDE)), spreading, np.ones(SIDE * SIDE), 1.0)
assert abs(states[-1].mean() - np.exp(-1.0)) <= 0.06

# With a removed value, active members recover to it and removed members return to inactive.
spreading = SpreadingInteraction('cycle', target='sites', beta=4.0, gamma=1.0, omega=1.0, removed=2.0)
initial = np.zeros(30)
initial[0] = 1.0
states = _states(NetworkSpace(nx.cycle_graph(30)), spreading, initial, 20.0)
assert set(np.unique(states)) == {0.0, 1.0, 2.0}
removed = np.argmax(states == 2.0, axis=0)
returned = [np.any(states[start:, site] == 0.0) for site, start in enumerate(removed) if states[start, site] == 2.0]
assert any(returned)

# Spreading by the number of neighbours activates more members early than by their fraction.
initial = np.zeros(SIDE * SIDE)
initial[0] = 1.0
forms = [
    _states(LatticeSpace((SIDE, SIDE)), SpreadingInteraction('s', target='sites', form=form), initial, 3.0)[-1]
    for form in ('number', 'fraction')
]
assert forms[0].sum() > forms[1].sum()

# An unknown form or values of the state that are not distinct raise an error.
for arguments, match in [({'form': 'power'}, 'form of spreading'), ({'removed': 1.0}, 'distinct value')]:
    with expect_error(ValidationError, match):
        SpreadingInteraction('spreading', target='sites', **arguments).prepare()

# Spreading moves the discrete state between its values by jumps at a rate.
assert SpreadingInteraction._law_classes == (JumpLaw,)

# A weighted edge holds its weight and its mark, and a group of them sits on the edges of a network.
edge = WeightedEdgeElement('edge', w=0.5)
assert (edge.w, edge.fresh) == (0.5, 1.0)
cycle = NetworkSpace(nx.cycle_graph(4))
edges = WeightedEdgeElement('edges', space=cycle, on='edges')
assert (edges.space, edges.on) == (cycle, 'edges')

# Fresh edges draw their weight once in [-1, 1] and keep it without noise, and older edges drift with noise.
weights = _weights(0.0, fresh=1.0)
assert np.all(np.abs(weights[1]) <= 1)
assert np.allclose(weights[1], weights[-1])
weights = _weights(0.1, fresh=0.0)
assert not np.allclose(weights[1], weights[0])
assert np.all(np.abs(weights[-1] - 5.0) < 1.5)
