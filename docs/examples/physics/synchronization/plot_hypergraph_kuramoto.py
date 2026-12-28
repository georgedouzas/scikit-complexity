"""
# Kuramoto on hypergraphs

Oscillators coupled only through the triangles of a hypergraph feel `sin(theta_j + theta_k - 2 theta_i)` from the two
other members of every triangle. The incoherent state never loses stability, and above a coupling a synchronized state
coexists with it, so where the oscillators end depends on where they start.
"""

# %%
# Forty oscillators with Lorentzian frequencies of half width 0.5 sit on all the triangles of the complete hypergraph.
# The three-body coupling `K2 = 8` lies above the onset `8 x 0.5 = 4` of the synchronized branch. The run starts from
# phases spread over the circle and stays incoherent.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import xgi
from sage.all__sagemath_symbolics import sin
from scipy import stats

from shared.checks import check_system
from shared.physics.oscillators import PhaseRotationInteraction, order_parameter
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges
from skcomplex.components.spaces import NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

PAIR = 2


TRIANGLE = 3


class SimplexCouplingInteraction(Interaction):
    """Kuramoto coupling through the simplices of a hypergraph, pairs and triangles.

    On a link, the focal oscillator `i` gets `K1 sin(theta_j - theta_i)`, and on a triangle `K2 sin(theta_j + theta_k -
    2 theta_i)` from its two other members `j` and `k`, as for neurons that fire in groups or species that compete in
    threes.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of oscillators on the nodes of a network with hyperedges.

        K1:
            The coupling of every link.

        K2:
            The coupling of every triangle.
    """

    def __init__(self, label: str, *, target: Role, K1: float = 0.0, K2: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.K1 = K1
        self.K2 = K2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the coupling of every oscillator to the rest of its links and triangles.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        theta, others = context.get_value(f'{self.target}.theta'), context.get_value(f'{self.target}.others')
        links = hyperedges(context.get_value('K1') * sin(others[0].theta - theta), size=PAIR)
        triangles = hyperedges(
            context.get_value('K2') * sin(others[0].theta + others[1].theta - 2 * theta),
            size=TRIANGLE,
        )
        self.laws_ = [DynamicLaw(target=theta.diff(context.get_value('time')), rate=links + triangles)]


class HypergraphKuramotoSystem(BaseSystem):
    """Kuramoto oscillators coupled in pairs and by three-body interactions.

    The three-body interactions act on the triangles of a hypergraph.

    Oscillator `i` follows `theta_i' = omega_i + (K1 / <k1>) sum_j sin(theta_j - theta_i) + (K2 / <k2>) sum_jk
    sin(theta_j + theta_k - 2 theta_i)` over the links `ij` and the triangles `ijk` of a random hypergraph, where `<k1>`
    and `<k2>` are the mean numbers of links and of triangles of a node. All-to-all, the triangle term is the three-body
    coupling of Skardal and Arenas, and the Ott-Antonsen reduction of Lorentzian frequencies of half width `width` gives
    `r' = -width r + K1 (r - r^3) / 2 + K2 (r^3 - r^5) / 2`. Without links, the incoherent state stays stable for every
    `K2`, and for `K2 > 8 width` a synchronized state of `r^2 = (1 + sqrt(1 - 8 width / K2)) / 2` coexists with it, so
    the order parameter depends on the initial phases and sweeps of the coupling show hysteresis. The system has the
    phases `oscillators.theta` and the order parameter `order`.

    Args:
        n_oscillators:
            The number of oscillators, the nodes of the hypergraph.

        K1:
            The pairwise coupling, divided by the mean number of links of a node.

        K2:
            The three-body coupling, divided by the mean number of triangles of a node.

        width:
            The half width of the Lorentzian distribution of the natural frequencies.

        links:
            The probability that a pair of oscillators is a link.

        triangles:
            The probability that a triple of oscillators is a triangle.

        phases:
            The initial phases, or `None` for phases drawn uniformly from the circle.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the hypergraph, the frequencies, and the phases.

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

    References:
        - Skardal and Arenas 2019
        - Majhi et al. 2022
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'hypergraph')

    def __init__(
        self,
        *,
        n_oscillators: int = 60,
        K1: float = 0.0,
        K2: float = 8.0,
        width: float = 0.5,
        links: float = 1.0,
        triangles: float = 1.0,
        phases: Sequence[float] | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = tuple(order_parameter('order', 'oscillators')),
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
        self.n_oscillators = n_oscillators
        self.K1 = K1
        self.K2 = K2
        self.width = width
        self.links = links
        self.triangles = triangles
        self.phases = phases

    @staticmethod
    def _get_simplices(n_oscillators: int, links: float, triangles: float, rng: np.random.Generator) -> xgi.Hypergraph:
        """Return a random hypergraph over the oscillators.

        The hypergraph has the given densities of links and of triangles.
        """
        return xgi.fast_random_hypergraph(n_oscillators, [links, triangles], seed=rng)

    def _build_system(self) -> System:
        """Return the system of Kuramoto oscillators coupled in pairs and by three-body interactions."""
        structure, rng = check_random_state(self.random_state).spawn(2)
        hypergraph = self._get_simplices(self.n_oscillators, self.links, self.triangles, structure)
        space = NetworkSpace(nx.complete_graph(self.n_oscillators), hyperedges=hypergraph)
        sizes = [len(members) for members in hypergraph.edges.members(dtype=list)]
        mean_links = max(PAIR * sizes.count(PAIR) / self.n_oscillators, 1.0)
        mean_triangles = max(TRIANGLE * sizes.count(TRIANGLE) / self.n_oscillators, 1.0)
        omega = self.width * stats.cauchy.ppf(rng.uniform(size=self.n_oscillators))
        theta = (
            rng.uniform(0, 2 * math.pi, self.n_oscillators)
            if self.phases is None
            else np.asarray(self.phases, dtype=float)
        )
        coupling = SimplexCouplingInteraction(
            'coupling',
            target='oscillators',
            K1=self.K1 / mean_links,
            K2=self.K2 / mean_triangles,
        )
        return System(
            self.label,
            components=[
                Element('oscillators', values={'theta': theta}, space=space),
                coupling,
                PhaseRotationInteraction('rotation', target='oscillators', omega=omega),
            ],
        )


SYSTEM = 'hypergraph_kuramoto'

system = HypergraphKuramotoSystem(n_oscillators=40, K2=8.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(81) * 0.5, observers=[observer])

# %%
# Hysteresis in the three-body coupling
# -------------------------------------
# A sweep of `K2` from incoherent phases keeps the order parameter near noise level, and a sweep from synchronized
# phases keeps it near one down to the onset of the branch, where it drops. The Ott-Antonsen branch
# `r^2 = (1 + sqrt(1 - 4 / K2)) / 2` is drawn for comparison.

couplings = np.linspace(1.0, 9.0, 5)
fig, ax = plt.subplots(figsize=(6, 4))
for label, phases in (('from incoherent phases', None), ('from synchronized phases', np.zeros(40))):
    order = []
    for coupling in couplings:
        system_system = HypergraphKuramotoSystem(n_oscillators=40, K2=coupling, phases=phases, random_state=0)
        run = system_system.prepare().simulate(horizon=np.arange(81) * 0.5)
        order.append(np.mean(np.asarray(run.get_values('order'))[-20:]))
    ax.plot(couplings, order, 'o-', label=label)
branch = couplings[couplings >= 4.0]
ax.plot(branch, np.sqrt((1 + np.sqrt(1 - 4.0 / branch)) / 2), '--', color='black', label='Ott-Antonsen branch')
ax.set_xlabel('three-body coupling K2')
ax.set_ylabel('time-averaged order parameter r')
ax.set_title('Bistability of oscillators coupled by triangles')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its drift is the direct sum over the links and triangles,
# strong triangle coupling keeps both the incoherent and the synchronized state, and the hypergraph holds links
# and triangles at the given densities.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _random_drift(system):
    """Return the problem, the phases at a random state, and the drift of a phase system there."""
    problem = system.prepare().system_._problem
    state = problem.initial_state.copy()
    state[:] = np.random.default_rng(3).uniform(0, 2 * math.pi, state.size)
    return problem, state, problem.drift(0.0, state, problem.initial_constants)


def _final_order(K2, phases):
    """Return the order parameter over the last quarter of a run of 40 oscillators coupled by triangles."""
    hypergraph = HypergraphKuramotoSystem(n_oscillators=40, K2=K2, phases=phases, random_state=0)
    return float(np.asarray(hypergraph.prepare().simulate(_horizon(40.0, 0.5)).get_values('order'))[-20:].mean())


check_system(HypergraphKuramotoSystem(n_oscillators=40, K2=8.0, random_state=0))
built = HypergraphKuramotoSystem(n_oscillators=8, K1=1.5, K2=2.0, links=0.5, triangles=0.5).prepare().system_
problem, state, drift = _random_drift(built)
coupling = built.components[1]
expected = np.asarray(built.components[2].omega).copy()
for hyperedge in built.components[0].space.prepare().hyperedges_:
    for member in hyperedge:
        others = [state[other] for other in hyperedge if other != member]
        strength = coupling.K1 if len(others) == 1 else coupling.K2
        expected[member] += strength * np.sin(sum(others) - len(others) * state[member])
assert np.allclose(problem.states.read(drift, 'oscillators.theta'), expected, atol=1e-12)
assert _final_order(8.0, None) < 0.3
assert _final_order(8.0, np.zeros(40)) > 0.9
assert _final_order(1.0, np.zeros(40)) < 0.3
for links, triangles in ((1.0, 1.0), (0.3, 0.1)):
    hypergraph = HypergraphKuramotoSystem(n_oscillators=12, links=links, triangles=triangles).prepare()
    sizes = [len(hyperedge) for hyperedge in hypergraph.system_.components[0].space.prepare().hyperedges_]
    assert abs(sizes.count(2) - 66 * links) <= 12
    assert abs(sizes.count(3) - 220 * triangles) <= 25
