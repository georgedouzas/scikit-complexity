"""
# Two-layer sepsis

Parenchymal and immune cells are two layers of phase oscillators whose couplings, the cytokines, adapt to their phase
differences. A low age constant lets both layers lock into the healthy, frequency-synchronized state, while a higher
one leaves them in a desynchronized, pathological state.
"""

# %%
# The example builds `TwoLayerSepsisSystem` with 20 cells per layer at the age constant `beta = pi / 2`. The observer
# saves every frame with the default blueprint, whose primary view is the network of cells with their phases.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Period, PerMember, Role, check_random_state


class CellOscillatorElement(Element):
    """Cell oscillators, functional units of a tissue layer reduced to a phase `phi`.

    `CellRotationInteraction` turns the phase at the natural frequency of every cell.

    Args:
        label:
            The label of the cell or of the group of cells.

        phi:
            The initial phase.

        space:
            The network whose nodes hold one cell each, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        phi: Annotated[float | Array, Period(2 * math.pi)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.phi = phi


class CellRotationInteraction(Interaction):
    """Rotation of the phase of cell oscillators at their natural frequency, `phi' = omega`.

    Healthy and pathological cells differ by their metabolism, which the natural frequency `omega` stands for.
    Couplings to other cells add to the rate of the phase.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells, whose value is `phi`.

        omega:
            The natural frequency of every cell.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        omega: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rotation of the phase.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.phi'), rate=context.get_value('omega'))]


class CytokineLinkElement(Element):
    """Link between two cells of a layer, with an adaptive cytokine coupling `kappa`.

    The fixed connectivity of every link is the constant `a` of `AdaptivePhaseCouplingInteraction`.

    Args:
        label:
            The label of the link or of the group on the edges.

        kappa:
            The initial adaptive coupling, between -1 and 1.

        space:
            The network whose edges hold one link each, or `None` for one link.

        on:
            The edges of the network that hold the links, `'edges'` for those of its graph or the name of a layer.
    """

    def __init__(
        self,
        label: str,
        *,
        kappa: Annotated[float | Array, RealSet.closed(-1, 1)] = 0.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.kappa = kappa


class AdaptivePhaseCouplingInteraction(Interaction):
    """Phase coupling of the cells of a layer through adaptive links.

    The links adapt to the phase differences they carry.

    Along the link from cell `j` to cell `i`, `dphi_i/dt += -(a_ij + kappa_ij) sin(phi_i - phi_j + alpha) / N` and
    `dkappa_ij/dt = -epsilon (kappa_ij + sin(phi_i - phi_j - beta))`. The phase lag `alpha` sets the preferred phase
    difference of the coupling, and the age constant `beta` the rule of the adaptation. The links are the group on
    the edges the coupling runs along, and the fixed connectivity `a` holds one value per link.

    Args:
        label:
            The label of the interaction.

        group:
            The label of the group the laws read at the positions of a cell.

        links:
            The path of the group of links on the edges, whose value is `kappa`.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.

        a:
            The fixed connectivity of every link, between 0 and 1.

        N:
            The number of cells of the layer, which normalizes the coupling.

        alpha:
            The phase lag of the coupling.

        beta:
            The age constant of the adaptation.

        epsilon:
            The adaptation rate.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        links: Role,
        space: CellSpace | None = None,
        a: Annotated[npt.ArrayLike, PerMember('links'), RealSet.closed(0, 1)] = 0.0,
        N: Annotated[float, RealSet.open(0, oo)] = 1.0,
        alpha: float = 0.0,
        beta: float = 0.0,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.links = links
        self.a = a
        self.N = N
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the coupling of the receiving cell and the adaptation of the link.

        Args:
            context:
                The namespace of the two cells of an edge, its link, and the constants, with the connectivity `a` of
                the link.
        """
        super()._prepare(context)
        s = context
        difference = s.get_value(f'{self.group}.phi', at='target') - s.get_value(f'{self.group}.phi', at='source')
        kappa = s.get_value(f'{self.group}.kappa', at='edge')
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.group}.phi', at='target'),
                rate=-(s.a + kappa) * sin(difference + s.alpha) / s.N,
            ),
            DynamicLaw(target=kappa, rate=-s.epsilon * (kappa + sin(difference - s.beta))),
        ]


class LayerCouplingInteraction(Interaction):
    """Coupling of every cell to its partner in another layer.

    It adds `dphi_i/dt += -sigma sin(phi_i - phi_j)`.

    It runs on the edges of the layer of the network that joins the partners, both ways.

    Args:
        label:
            The label of the interaction.

        group:
            The label of the group the laws read at the positions of a cell.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.

        sigma:
            The strength of the coupling between the layers.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        space: CellSpace | None = None,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.sigma = sigma

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull of the receiving cell towards its partner.

        Args:
            context:
                The namespace of the two cells of an edge and the constants.
        """
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.group}.phi', at='target'),
                rate=-s.sigma
                * sin(s.get_value(f'{self.group}.phi', at='target') - s.get_value(f'{self.group}.phi', at='source')),
            ),
        ]


class TwoLayerSepsisSystem(BaseSystem):
    """The two-layer model of tumour disease and sepsis.

    Its parenchymal and immune cells are adaptive oscillators.

    The parenchymal layer of `n_cells` phase oscillators couples through fixed links `a_ij`, drawn as 1 with the
    probability `connectivity`, and adaptive cytokine links `kappa_ij`. The immune layer couples through adaptive links
    alone, which adapt ten times faster, and every cell couples to its partner in the other layer with strength `sigma`.
    Following Eqs. (40) and (41) of Berner et al. (2023), `dphi_i/dt = omega_i - sum_j (a_ij + kappa_ij) sin(phi_i -
    phi_j + alpha) / N - sigma sin(phi_i - phi_i')` and `dkappa_ij/dt = -epsilon (kappa_ij + sin(phi_i - phi_j -
    beta))`. The healthy state is the frequency-synchronized one, and the age constant `beta` and a fraction
    `pathological` of cells with another natural frequency push the layers into desynchronized, pathological states. The
    system has the phases `cells.phi`, the parenchymal cells first and the immune cells after, and the couplings
    `parenchymal_links.kappa` and `immune_links.kappa`.

    Args:
        n_cells:
            The number of cells of each layer.

        beta:
            The age constant of the adaptation.

        sigma:
            The coupling between the layers.

        pathological:
            The fraction of pathological parenchymal cells.

        omega_healthy:
            The natural frequency of healthy parenchymal cells.

        omega_pathological:
            The natural frequency of pathological parenchymal cells.

        omega_immune:
            The natural frequency of the immune cells.

        alpha_p:
            The phase lag of the parenchymal layer.

        alpha_s:
            The phase lag of the immune layer.

        epsilon_p:
            The adaptation rate of the parenchymal links.

        epsilon_s:
            The adaptation rate of the immune links.

        connectivity:
            The probability of a fixed parenchymal link.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the fixed links, the pathological cells, and the initial phases and couplings.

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
        - Sawicki et al. 2022
        - Berner et al. 2023
    """

    _topics = ('sepsis', 'adaptive network', 'multiplex', 'phase oscillators', 'ode')

    def __init__(
        self,
        *,
        n_cells: int = 20,
        beta: float = 0.5 * math.pi,
        sigma: float = 1.0,
        pathological: float = 0.0,
        omega_healthy: float = 0.0,
        omega_pathological: float = 1.0,
        omega_immune: float = 0.0,
        alpha_p: float = 0.3 * math.pi,
        alpha_s: float = 0.35 * math.pi,
        epsilon_p: float = 0.03,
        epsilon_s: float = 0.3,
        connectivity: float = 0.5,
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
        self.n_cells = n_cells
        self.beta = beta
        self.sigma = sigma
        self.pathological = pathological
        self.omega_healthy = omega_healthy
        self.omega_pathological = omega_pathological
        self.omega_immune = omega_immune
        self.alpha_p = alpha_p
        self.alpha_s = alpha_s
        self.epsilon_p = epsilon_p
        self.epsilon_s = epsilon_s
        self.connectivity = connectivity

    def _build_system(self) -> System:
        """Return the system of the two-layer model of tumour disease and sepsis."""
        rng = check_random_state(self.random_state)
        n = self.n_cells
        parenchyma = nx.complete_graph(range(n), create_using=nx.DiGraph)
        parenchyma.add_nodes_from(range(n, 2 * n))
        immune = nx.DiGraph()
        immune.add_nodes_from(range(2 * n))
        immune.add_edges_from((i, j) for i in range(n, 2 * n) for j in range(n, 2 * n) if i != j)
        partners = nx.DiGraph()
        partners.add_nodes_from(range(2 * n))
        partners.add_edges_from([(i, i + n) for i in range(n)] + [(i + n, i) for i in range(n)])
        space = NetworkSpace(parenchyma, layers={'immune': immune, 'partners': partners})
        frequencies = np.full(2 * n, self.omega_immune)
        sick = rng.random(n) < self.pathological
        frequencies[:n] = np.where(sick, self.omega_pathological, self.omega_healthy)
        cells = CellOscillatorElement('cells', phi=rng.uniform(0, 2 * math.pi, 2 * n), space=space)
        edges = n * (n - 1)
        kappa = rng.uniform(-1, 1, edges)
        connectivity = (rng.random(edges) < self.connectivity).astype(float)
        parenchymal_links = CytokineLinkElement('parenchymal_links', kappa=kappa, space=space.get_cells('edges'))
        immune_links = CytokineLinkElement(
            'immune_links',
            kappa=rng.uniform(-1, 1, edges),
            space=space.get_cells('immune'),
        )
        return System(
            self.label,
            components=[
                cells,
                parenchymal_links,
                immune_links,
                CellRotationInteraction('rotation', target='cells', omega=frequencies),
                AdaptivePhaseCouplingInteraction(
                    'parenchymal_coupling',
                    group='cells',
                    links='parenchymal_links',
                    a=connectivity,
                    N=n,
                    alpha=self.alpha_p,
                    beta=self.beta,
                    epsilon=self.epsilon_p,
                ),
                AdaptivePhaseCouplingInteraction(
                    'immune_coupling',
                    group='cells',
                    links='immune_links',
                    space=CellSpace(kind='edges', params={'layer': 'immune'}),
                    N=n,
                    alpha=self.alpha_s,
                    beta=self.beta,
                    epsilon=self.epsilon_s,
                ),
                LayerCouplingInteraction(
                    'interlayer',
                    group='cells',
                    space=CellSpace(kind='edges', params={'layer': 'partners'}),
                    sigma=self.sigma,
                ),
            ],
        )


SYSTEM = 'two_layer_sepsis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = TwoLayerSepsisSystem(random_state=0).prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# Healthy and pathological states
# -------------------------------
# The spread of the mean frequencies of the parenchymal cells should vanish in the healthy state, at a low `beta`, and
# stay large in the pathological one.

betas = np.linspace(0.2, 0.6, 5) * math.pi
spreads = []
for beta in betas:
    run = TwoLayerSepsisSystem(beta=beta, random_state=0).prepare().simulate(horizon=np.arange(201))
    phases = np.unwrap(run.get_values('cells.phi'), axis=0)
    spreads.append(((phases[-1] - phases[-51]) / 50)[:20].std())
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(betas / math.pi, spreads, 'o-')
ax.set_xlabel('age constant beta / pi')
ax.set_ylabel('spread of the parenchymal frequencies')
ax.set_title('The age constant desynchronizes the tissue')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the layers lock their frequencies at a low age constant and
# lose synchrony at `beta = pi / 2`, and the cytokine couplings stay in `[-1, 1]`.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _frequency_spread(age):
    """Return the spread of the mean frequencies of the parenchymal cells over the last 100 time units."""
    run = TwoLayerSepsisSystem(beta=age, random_state=0).prepare().simulate(_frames(300, 1.0))
    phases = np.unwrap(run.get_values('cells.phi'), axis=0)
    return float(((phases[-1] - phases[-101]) / 100)[:20].std())


check_system(TwoLayerSepsisSystem(random_state=0))

assert _frequency_spread(0.25 * math.pi) < 0.02
assert _frequency_spread(0.5 * math.pi) > 0.1

run = TwoLayerSepsisSystem(random_state=0).prepare().simulate(_frames(100, 1.0))
for links in ('parenchymal_links', 'immune_links'):
    assert np.abs(run.get_values(f'{links}.kappa')).max() <= 1.0 + 1e-6
