"""
# Adaptive flow network

The vessels of a grid fed at one corner and drained everywhere else widen when the pressure drop along them is large and
narrow otherwise. The conductances settle where every vessel carries the same pressure drop, so trunks form near the
source and the distal vessels stay thin.
"""

# %%
# The example builds `AdaptiveFlowNetworkSystem` on a grid of 6 by 6 nodes, and the observer saves every frame with the
# default blueprint, whose primary view is the network with the conductances on its edges.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Call, Observable, Role, check_random_state


class VesselSegmentElement(Element):
    """Vessel segment on an edge of a transport network.

    Its conductance adapts to the flow it carries.

    Args:
        label:
            The label of the segment or of the group on the edges.

        C:
            The initial conductance.

        space:
            The space whose sites hold one member each, or `None` for one member.

        on:
            `'edges'` for one member per edge of a network space, or `None` for one per site.
    """

    def __init__(
        self,
        label: str,
        *,
        C: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.C = C


class FlowAdaptationInteraction(Interaction):
    """Adaptation of the conductances of a transport network to its pressure drops.

    The pressure drops are those of its Kirchhoff flows.

    The nodes accumulate no fluid, so the pressures `p` solve the mass balance `h_i = sum_j C_ij (p_i - p_j)` with
    the external flows `h`, which sum to zero, at every instant. Every conductance follows `dC_ij/dt = C_ij (alpha1
    |p_i - p_j|^gamma - alpha2)`: it grows with the power dissipated along its edge and decays at a constant rate. The
    balance is solved numerically with the pressure of the first node fixed at zero.

    Args:
        label:
            The label of the interaction.

        vessels:
            The path of the group of vessel segments on the edges.

        edges:
            The ends of every edge, in the order of the group.

        h:
            The external flow of every node, positive for sources and negative for sinks.

        alpha1:
            The growth of the conductance with the pressure drop.

        alpha2:
            The decay rate of the conductance.

        gamma:
            The exponent of the pressure drop.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        vessels: Role,
        edges: Sequence[tuple[int, int]] = (),
        h: Sequence[float] = (),
        alpha1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        alpha2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        gamma: Annotated[float, RealSet.open(0, oo)] = 2.0,
    ) -> None:
        super().__init__(label)
        self.vessels = vessels
        self.edges = edges
        self.h = h
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the adaptation of every conductance to the pressure drop.

        The pressure drop is that of the current flows.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        s = context
        rate = Call(self._get_adaptation, (s.vessels.C, s.alpha1, s.alpha2, s.gamma), vectorized=True)
        self.laws_: list[BaseLaw] = [RateLaw(s.vessels.C, rate)]

    def _get_adaptation(
        self,
        t: float,
        C: npt.NDArray[np.float64],
        alpha1: npt.NDArray[np.float64],
        alpha2: npt.NDArray[np.float64],
        gamma: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Return the rates of the conductances at the pressures of the mass balance."""
        drops = self._get_pressure_drops(np.asarray(C, dtype=float))
        return C * (alpha1 * np.abs(drops) ** gamma - alpha2)

    def _get_pressure_drops(self, C: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the pressure drop `p_i - p_j` along every edge.

        It solves `h = K p` with the first pressure at zero.
        """
        ends = np.asarray(self.edges, dtype=int).reshape(-1, 2)
        size = len(self.h)
        laplacian = np.zeros((size, size))
        np.add.at(laplacian, (ends[:, 0], ends[:, 0]), C)
        np.add.at(laplacian, (ends[:, 1], ends[:, 1]), C)
        np.add.at(laplacian, (ends[:, 0], ends[:, 1]), -C)
        np.add.at(laplacian, (ends[:, 1], ends[:, 0]), -C)
        pressures = np.zeros(size)
        pressures[1:] = np.linalg.lstsq(laplacian[1:, 1:], np.asarray(self.h, dtype=float)[1:], rcond=None)[0]
        return pressures[ends[:, 0]] - pressures[ends[:, 1]]


class AdaptiveFlowNetworkSystem(BaseSystem):
    """A square grid of vessels whose conductances adapt.

    It is fed at one corner and drained at every other node.

    The pressures balance the flows at every node, `h_i = sum_j C_ij (p_i - p_j)`, and every conductance grows with the
    dissipated power and decays, `dC_ij/dt = C_ij (alpha1 |p_i - p_j|^gamma - alpha2)`. Under a steady supply the
    network settles where every surviving vessel carries the same pressure drop `(alpha2 / alpha1)^(1 / gamma)`, so the
    conductances grow with the flow each vessel must carry: the vessels near the source thicken into trunks and the
    distal ones stay thin. The system has the conductances `vessels.C` on the edges of the grid.

    Args:
        side:
            The number of nodes along each side of the grid.

        alpha1:
            The growth of the conductance with the pressure drop.

        alpha2:
            The decay rate of the conductance.

        gamma:
            The exponent of the pressure drop.

        inflow:
            The flow into the source at the first corner, which the other nodes drain equally, or `None` for the number
            of edges.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial conductances.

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
        - Hu and Cai 2013
        - Martens and Klemm 2017
        - Berner et al. 2023
    """

    _topics = ('adaptive network', 'vasculature', 'kirchhoff', 'remodelling', 'ode')

    def __init__(
        self,
        *,
        side: int = 6,
        alpha1: float = 1.0,
        alpha2: float = 1.0,
        gamma: float = 2.0,
        inflow: float | None = None,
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
        self.side = side
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.gamma = gamma
        self.inflow = inflow

    def _build_system(self) -> System:
        """Return the system of a square grid of vessels."""
        graph = nx.convert_node_labels_to_integers(nx.grid_2d_graph(self.side, self.side))
        space = NetworkSpace(graph).prepare()
        sources, targets = space.edges_[None]
        n_nodes, n_edges = graph.number_of_nodes(), len(sources)
        supply = float(n_edges) if self.inflow is None else self.inflow
        h = np.full(n_nodes, -supply / (n_nodes - 1))
        h[0] = supply
        rng = check_random_state(self.random_state)
        vessels = VesselSegmentElement('vessels', C=rng.uniform(0.5, 1.5, n_edges), space=space, on='edges')
        adaptation = FlowAdaptationInteraction(
            'adaptation',
            vessels='vessels',
            edges=tuple(zip(sources.tolist(), targets.tolist(), strict=True)),
            h=tuple(h.tolist()),
            alpha1=self.alpha1,
            alpha2=self.alpha2,
            gamma=self.gamma,
        )
        return System(self.label, elements=[vessels], interactions=[adaptation])


SYSTEM = 'adaptive_flow_network'

system = AdaptiveFlowNetworkSystem(random_state=0).prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.1)

# %%
# Balanced pressure drops
# -----------------------
# At the fixed point of `dC/dt = C (alpha1 |dp|^gamma - alpha2)` every pressure drop is `(alpha2 / alpha1)^(1 /
# gamma) = 1`, and the conductances grow towards the source at the corner. The pressures solve `h = K p` with the
# first pressure at zero, where `K` is the Laplacian of the grid weighted by the final conductances.

conductances = trajectory.get_values('vessels.C')
adaptation = system.interactions[0]
ends = np.asarray(adaptation.edges, dtype=int).reshape(-1, 2)
weighted = nx.Graph()
weighted.add_weighted_edges_from((i, j, c) for (i, j), c in zip(ends, conductances[-1], strict=True))
laplacian = nx.laplacian_matrix(weighted, nodelist=range(len(adaptation.h))).toarray()
pressures = np.zeros(len(adaptation.h))
pressures[1:] = np.linalg.lstsq(laplacian[1:, 1:], np.asarray(adaptation.h, dtype=float)[1:], rcond=None)[0]
drops = np.abs(pressures[ends[:, 0]] - pressures[ends[:, 1]])
graph = nx.convert_node_labels_to_integers(nx.grid_2d_graph(6, 6), label_attribute='position')
positions = nx.get_node_attributes(graph, 'position')
fig, (network, balance) = plt.subplots(1, 2, figsize=(11, 4.5))
nx.draw_networkx_edges(
    graph,
    positions,
    edgelist=list(adaptation.edges),
    width=1 + 4 * conductances[-1] / conductances[-1].max(),
    ax=network,
)
nx.draw_networkx_nodes(graph, positions, node_size=20, ax=network)
network.set_title('Conductances at the end, source at the corner')
balance.plot(trajectory.times, conductances, lw=0.6)
balance.set_xlabel('time')
balance.set_ylabel('conductance')
balance.set_title(f'Pressure drops at the end: {drops.min():.3f} to {drops.max():.3f}')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, every vessel settles at the pressure drop of balanced
# adaptation, and the vessels at the source thicken.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(AdaptiveFlowNetworkSystem(random_state=0))

balanced = AdaptiveFlowNetworkSystem(alpha1=1.0, alpha2=4.0, gamma=2.0, random_state=0).prepare().system_
final = balanced.prepare().simulate(_frames(40, 1.0)).get_values('vessels.C')[-1]
np.testing.assert_allclose(np.abs(balanced.interactions[0]._get_pressure_drops(final)), 2.0, rtol=1e-3)

final = AdaptiveFlowNetworkSystem(random_state=0).prepare().simulate(_frames(40, 1.0)).get_values('vessels.C')[-1]
assert final[:2].min() > np.median(final)
