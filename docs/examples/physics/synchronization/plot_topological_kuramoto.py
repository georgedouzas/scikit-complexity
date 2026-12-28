"""
# Topological Kuramoto

Phases on the nodes and links of a clique complex couple through its incidence. The link phases feel the sines of their
projections on the nodes and on the triangles, and the two layers scale each other's coupling by their order parameters.
"""

# %%
# A run at a coupling above the transition shows the order parameter of the projections of the link phases rise.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.sparse
from sage.all__sagemath_symbolics import Expression, cos, sin, sqrt

from shared.checks import check_system
from shared.physics.oscillators import PhaseOscillatorElement, PhaseRotationInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import codifferential, exterior_derivative, reduction
from skcomplex.components.spaces import BaseSpace, CellComplexSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

MODELS = ('NL', 'NLT')


class TriangleElement(Element):
    """Triangles of a cell complex with the unit weight `w`, which the order parameter of the triangles reduces over.

    Args:
        label:
            The label of the group on the triangles.

        w:
            The weight of every triangle.

        space:
            The cell complex of the triangles, or `None` for one triangle.
    """

    def __init__(self, label: str, *, w: object = 1.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space, on='hyperedges' if space is not None else None)
        self.w = w


class LinkOscillatorElement(PhaseOscillatorElement):
    """Phase oscillator on a link, drawn as a cell coloured by its phase."""

    _visual = ('cell', {'state': 'theta'})


class NodeCouplingInteraction(Interaction):
    """Coupling of the phases on the nodes of a cell complex through its links.

    The node phases turn by `K R_links codifferential(sin(d theta))`, where `R_links` is the order parameter of the
    projection `codifferential(phi)` of the link phases on the nodes, as in the topological synchronization of
    Ghorbanchian et al.

    Args:
        label:
            The label of the interaction.

        nodes:
            The path of the phases on the nodes.

        links:
            The path of the phases on the links.

        K:
            The coupling.
    """

    def __init__(self, label: str, *, nodes: Role, links: Role, K: float = 1.0) -> None:
        super().__init__(label)
        self.nodes = nodes
        self.links = links
        self.K = K

    @staticmethod
    def _get_order_of(expression: Expression, over: SimpleNamespace) -> Expression:
        """Return the modulus of the mean unit vector of the angles of an expression over a group."""
        return sqrt(
            reduction(cos(expression), kind='mean', over=over) ** 2
            + reduction(sin(expression), kind='mean', over=over) ** 2,
        )

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the node phases.

        Args:
            context:
                The namespace of the nodes, the links, the time `t`, and the constants.
        """
        super()._prepare(context)
        nodes, links = context.get_value(self.nodes), context.get_value(self.links)
        order = NodeCouplingInteraction._get_order_of(codifferential(links.theta), nodes)
        rate = context.get_value('K') * order * codifferential(sin(exterior_derivative(nodes.theta)))
        self.laws_ = [DynamicLaw(target=nodes.theta.diff(context.get_value('time')), rate=rate)]


class LinkCouplingInteraction(Interaction):
    """Coupling of the phases on the links of a cell complex through its nodes and its triangles.

    The link phases turn by `K (R_nodes d(sin(codifferential(phi))) - codifferential(sin(d phi)))`, Eq. 6 of the review
    of Majhi, Perc, and Ghosh. With triangles, Eq. 8, the coupling through the nodes is scaled by `R_nodes R_up` and the
    coupling through the triangles by `R_links`, where `R_up` is the order parameter of the projection `d phi` of the
    link phases on the triangles.

    Args:
        label:
            The label of the interaction.

        links:
            The path of the phases on the links.

        nodes:
            The path of the phases on the nodes.

        triangles:
            The path of the element on the triangles, or `None` for the coupling of Eq. 6.

        K:
            The coupling.
    """

    def __init__(
        self,
        label: str,
        *,
        links: Role,
        nodes: Role,
        triangles: Role | None = None,
        K: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.links = links
        self.nodes = nodes
        self.triangles = triangles
        self.K = K

    @staticmethod
    def _get_order_of(expression: Expression, over: SimpleNamespace) -> Expression:
        """Return the modulus of the mean unit vector of the angles of an expression over a group."""
        return sqrt(
            reduction(cos(expression), kind='mean', over=over) ** 2
            + reduction(sin(expression), kind='mean', over=over) ** 2,
        )

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the link phases.

        Args:
            context:
                The namespace of the links, the nodes, the triangles, the time `t`, and the constants.
        """
        super()._prepare(context)
        links, nodes = context.get_value(self.links), context.get_value(self.nodes)
        down = exterior_derivative(sin(codifferential(links.theta)))
        up = codifferential(sin(exterior_derivative(links.theta)))
        node_order = LinkCouplingInteraction._get_order_of(nodes.theta, nodes)
        if self.triangles is None:
            rate = context.get_value('K') * (node_order * down - up)
        else:
            order_down = LinkCouplingInteraction._get_order_of(codifferential(links.theta), nodes)
            order_up = LinkCouplingInteraction._get_order_of(
                exterior_derivative(links.theta),
                context.get_value(self.triangles),
            )
            rate = context.get_value('K') * (node_order * order_up * down - order_down * up)
        self.laws_ = [DynamicLaw(target=links.theta.diff(context.get_value('time')), rate=rate)]


class TopologicalKuramotoSystem(BaseSystem):
    """Phases on the nodes and links of a clique complex.

    The phases are coupled through its incidence by order parameters.

    Node phases follow `theta' = omega + K R_links codifferential(sin(d theta))`. Link phases follow `phi' = omega + K
    R_nodes d(sin(codifferential(phi))) - K codifferential(sin(d phi))`. With the signs of `codifferential`, these are
    the Nodes-Links system of Ghorbanchian et al. (2021), Eq. 6 of the review of Majhi, Perc, and Ghosh (2022,
    arXiv 2203.06601 §III), which is the source at hand. Here `R_nodes` is the order parameter of the node phases and
    `R_links` that of the projection of the link phases on the nodes. The review takes frequencies of mean `Omega` and
    standard deviation `1 / tau`, with `Omega = 2` and `tau = 1` for its Fig. 2, on complexes of 500 nodes. The mean 0,
    the size, and the random graph are choices of this system.

    The Nodes-Links-Triangles system, `model='NLT'`, Eq. 8 of the review, scales the coupling of the link phases through
    the nodes by `R_nodes R_up` and through the triangles by `R_links`, where `R_up` is the order parameter of the
    projection of the link phases on the triangles. Every projection then couples to another, so all three order
    constants jump together at one explosive transition, while in the Nodes-Links system `R_up` moves on its own. The
    system has a group `triangles` of unit weights on the faces for the Nodes-Links-Triangles system, which only gives
    the order parameter of the projection on the triangles. The rotations `node_rotation` and `link_rotation` hold
    the natural frequencies.

    Args:
        n_nodes:
            The number of nodes of the random graph.

        density:
            The probability of every edge of the random graph.

        coupling:
            The coupling `K`.

        width:
            The standard deviation of the natural frequencies of the nodes and the links.

        model:
            The coupling, `'NL'` for the Nodes-Links system or `'NLT'` for the Nodes-Links-Triangles system.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the graph, the frequencies, and the initial phases.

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
            The model is neither `'NL'` nor `'NLT'`.

    References:
        - Majhi, Perc, and Ghosh 2022
        - Ghorbanchian et al. 2021
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'simplicial complex', 'cell complex', 'explosive')

    @staticmethod
    def _get_modulus(values: object) -> float:
        """Return the modulus of the mean of the unit vectors of some angles.

        The modulus is 0 without angles.
        """
        angles = np.ravel(np.asarray(values, dtype=float))
        return float(np.abs(np.exp(1j * angles).mean())) if angles.size else 0.0

    @staticmethod
    def _get_node_order(t: float, values: Mapping[str, object]) -> float:
        """Return the order parameter of the node phases."""
        del t
        return TopologicalKuramotoSystem._get_modulus(values['nodes.theta'])

    @staticmethod
    def _link_order(
        edges: scipy.sparse.csr_array,
        faces: scipy.sparse.csr_array,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the mean order parameter of the projections of the link phases.

        The projections are those on the nodes and on the triangles.
        """
        del t
        phases = np.ravel(np.asarray(values['links.theta'], dtype=float))
        return (
            TopologicalKuramotoSystem._get_modulus(edges.T @ phases)
            + TopologicalKuramotoSystem._get_modulus(faces @ phases)
        ) / 2

    def __init__(
        self,
        *,
        n_nodes: int = 30,
        density: float = 0.4,
        coupling: float = 2.0,
        width: float = 1.0,
        model: str = 'NL',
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
        self.density = density
        self.coupling = coupling
        self.width = width
        self.model = model

    @staticmethod
    def _get_topological_observables(space: CellComplexSpace) -> list[Observable]:
        """Return the order parameters of the node phases and the link phase projections."""
        return [
            Observable('node_order', function=TopologicalKuramotoSystem._get_node_order),
            Observable(
                'link_order',
                function=partial(TopologicalKuramotoSystem._link_order, *space.incidences_[:2]),
            ),
        ]

    def _check(self) -> None:
        """Raise an error for a model constant the system cannot take.

        Raises:
            ValidationError:
                The model is neither `'NL'` nor `'NLT'`.
        """
        super()._check()
        if self.model not in MODELS:
            error_msg = f'The model of {self._get_owner()} is {self.model!r}. Use one of {", ".join(MODELS)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the phases on the nodes and links of a clique complex of a random graph."""
        rng = check_random_state(self.random_state)
        graph = nx.gnp_random_graph(self.n_nodes, self.density, seed=self.random_state)
        space = CellComplexSpace(NetworkSpace(graph), faces='cliques').prepare()
        n_links = space.incidences_[0].shape[0]
        node_phases = rng.uniform(-np.pi, np.pi, self.n_nodes)
        node_frequencies = rng.normal(0.0, self.width, self.n_nodes)
        link_phases = rng.uniform(-np.pi, np.pi, n_links)
        link_frequencies = rng.normal(0.0, self.width, n_links)
        nodes = PhaseOscillatorElement(
            'nodes',
            theta=node_phases,
            space=space,
        )
        links = LinkOscillatorElement(
            'links',
            theta=link_phases,
            space=space,
            on='edges',
        )
        elements: list[Element] = [nodes, links]
        triangles = None
        if self.model == 'NLT':
            elements.append(TriangleElement('triangles', space=space))
            triangles = 'triangles'
        interactions = [
            PhaseRotationInteraction('node_rotation', target='nodes', omega=node_frequencies),
            PhaseRotationInteraction('link_rotation', target='links', omega=link_frequencies),
            NodeCouplingInteraction('node_coupling', nodes='nodes', links='links', K=self.coupling),
            LinkCouplingInteraction(
                'link_coupling',
                links='links',
                nodes='nodes',
                triangles=triangles,
                K=self.coupling,
            ),
        ]
        observables = () if self.observables else tuple(self._get_topological_observables(space))
        return System(self.label, components=[*elements, *interactions], observables=observables)


SYSTEM = 'topological_kuramoto'

system = TopologicalKuramotoSystem(coupling=8.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system.prepare().simulate(observers=[observer], horizon=np.arange(41) * 0.5)

# %%
# Synchronization against the coupling
# ------------------------------------
# The order parameter of the link phases at the end of a run grows from its noise level at zero coupling.

couplings = np.linspace(0.0, 8.0, 5)
orders = []
for coupling in couplings:
    system_system = TopologicalKuramotoSystem(coupling=coupling)
    run = system_system.prepare().simulate(horizon=np.arange(41) * 0.5)
    orders.append(np.mean(run.get_values('link_order')[-10:]))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(couplings, orders, 'o-')
ax.set_xlabel('coupling K')
ax.set_ylabel('order parameter of the link phases')
ax.set_title('Synchronization of the phases on links')
plt.show()

# %%
# Nodes-Links-Triangles coupling
# ------------------------------
# In the Nodes-Links-Triangles system every coupling is scaled by the order of another projection, so the node, link,
# and triangle phases should all stay incoherent at weak coupling and synchronize together at a stronger one, while the
# nodes of the Nodes-Links system already synchronize at weak coupling.

weak = [0.25, 0.5, 1.0, 2.0]
fig, ax = plt.subplots(figsize=(6, 4))
for model in ('NL', 'NLT'):
    orders = []
    for coupling in weak:
        system_system = TopologicalKuramotoSystem(coupling=coupling, model=model)
        run = system_system.prepare().simulate(horizon=np.arange(41) * 0.5)
        orders.append(np.mean(run.get_values('node_order')[-10:]))
    ax.plot(weak, orders, 'o-', label=model)
ax.set_xlabel('coupling K')
ax.set_ylabel('order parameter of the node phases')
ax.set_title('Nodes-Links and Nodes-Links-Triangles systems')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the rates of the phases follow the boundary matrices of
# the Nodes-Links and Nodes-Links-Triangles equations, the link order grows with the coupling, and at weak
# coupling the nodes synchronize without the triangles but not with them.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _final_order(coupling, model='NL', name='link_order'):
    """Return the mean over the last frames of an order parameter of a run at a coupling."""
    complex_ = TopologicalKuramotoSystem(coupling=coupling, model=model, random_state=0)
    return float(np.mean(complex_.prepare().simulate(horizon=_horizon(40, 0.2)).get_values(name)[-20:]))


check_system(TopologicalKuramotoSystem(coupling=8.0))
assert _final_order(8.0) - _final_order(0.0) >= 0.3
built = TopologicalKuramotoSystem(n_nodes=8, density=0.8, coupling=1.5).prepare().system_
problem = built._problem
state = problem.initial_state
rates = problem.drift(0.0, state, problem.initial_constants)
edges, faces = built.components[0].space.incidences_[:2]
theta, phi = state[:8], state[8:]
omega_nodes = problem.constants.read(problem.initial_constants, 'node_rotation.omega')
omega_links = problem.constants.read(problem.initial_constants, 'link_rotation.omega')
down_order = np.abs(np.exp(-1j * (edges.T @ phi)).mean())
node_order = np.abs(np.exp(1j * theta).mean())
expected_nodes = omega_nodes - 1.5 * down_order * (edges.T @ np.sin(edges @ theta))
expected_links = omega_links - 1.5 * (node_order * (edges @ np.sin(edges.T @ phi)) + faces.T @ np.sin(faces @ phi))
assert np.allclose(rates[:8], np.ravel(expected_nodes))
assert np.allclose(rates[8:], np.ravel(expected_links))
built = TopologicalKuramotoSystem(n_nodes=8, density=0.8, coupling=1.5, model='NLT').prepare().system_
problem = built._problem
state = problem.initial_state
rates = problem.drift(0.0, state, problem.initial_constants)
edges, faces = built.components[0].space.incidences_[:2]
theta, phi = state[:8], state[8:]
omega_links = problem.constants.read(problem.initial_constants, 'link_rotation.omega')
down_order = np.abs(np.exp(1j * (edges.T @ phi)).mean())
up_order = np.abs(np.exp(1j * (faces @ phi)).mean())
node_order = np.abs(np.exp(1j * theta).mean())
expected = omega_links - 1.5 * (
    node_order * up_order * (edges @ np.sin(edges.T @ phi)) + down_order * (faces.T @ np.sin(faces @ phi))
)
assert faces.shape[0] > 0
assert np.allclose(rates[8:], np.ravel(expected))
assert _final_order(0.5, 'NL', 'node_order') > 0.9
assert _final_order(0.5, 'NLT', 'node_order') < 0.4
