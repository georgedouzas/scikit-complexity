"""
# Nanotube and gap junction exchange

A hundred cells in ten modules exchange a substance with their neighbours through gap junctions, metabolize it, and
pass extra substance through tunnelling nanotubes. With nanotubes 20% stronger than the critical strength, the
exchange is no longer stable: the substance accumulates in the densest module and spreads to its neighbours, while
it fades elsewhere. The view shows the network at the end of the run, bright in the module where the substance grows
and dark where it has faded.
"""

# %%
# The example builds `NanotubeGapJunctionExchangeSystem` on a modular Erdős-Rényi network of 100 cells like the default,
# with the metabolism `alpha = 1`, `beta = 10`, and the gap junctions `g = 0.1`. The critical strength `xi_crit` of the
# nanotubes is where the largest eigenvalue of `xi A - g L` reaches `alpha / beta`, found by root finding, and the run
# sets `xi = 1.2 xi_crit`. The observer saves every second frame with the default blueprint, whose primary view is the
# network colored by the concentrations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hill
from skcomplex.components.laws.utils import laplacian as graph_laplacian
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state


class ExchangingCellElement(Element):
    """Cells that metabolize a substance and exchange it with their neighbours.

    Args:
        label:
            The label of the field of cells.

        x:
            The initial concentration of the substance.

        space:
            The space whose sites hold one member each, or `None` for one member.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float | Array = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


class MetabolismInteraction(Interaction):
    """Michaelis-Menten metabolism of a substance, `dx/dt = -alpha x / (beta + x)`.

    The concentration of a cell that exchanges the substance with its neighbours follows `dx_i/dt = -alpha x_i /
    (beta + x_i) + Σ_j [g (x_j - x_i) + xi A_ij x_j]`, where the first term is the metabolism, `g` the exchange
    coefficient of the gap junctions, and `xi` the strength of the tunnelling nanotubes along the same links. The sum
    over the neighbours is an interaction along the links of a network of cells.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells, whose value is `x`.

        alpha:
            The maximal rate of metabolism.

        beta:
            The half-saturation concentration of metabolism.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the metabolism of the substance.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context.get_value(self.target)
        self.laws_ = [DynamicLaw(target=s.x, rate=-context.get_value('alpha') * hill(s.x, context.get_value('beta')))]


class NanotubeGapJunctionExchangeSystem(BaseSystem):
    """The intercellular exchange of a substance on a network.

    It runs through gap junctions and tunnelling nanotubes.

    Every cell metabolizes the substance at the Michaelis-Menten rate `alpha x / (beta + x)` and exchanges it with its
    neighbours, by diffusion `g (x_j - x_i)` through gap junctions and by the transfer `xi x_j` through nanotubes. The
    state without substance is stable while the largest eigenvalue of `xi A - g L` stays below `alpha / beta`, where `A`
    is the adjacency and `L` the Laplacian of the network. Past the threshold `xi_crit` the nanotubes destabilize the
    communication and the concentrations grow. On a regular graph of degree `k`, `xi_crit = alpha / (beta k)`. The
    system has the concentrations `cells.x`, one value per node.

    Args:
        graph:
            The NetworkX graph of the gap junctions, or `None` for a modular Erdős-Rényi network of 100 cells in ten
            modules, with an attachment probability of 0.03 overall and 90% of the links within modules.

        alpha:
            The maximal rate of metabolism.

        beta:
            The half-saturation concentration of metabolism.

        g:
            The exchange coefficient of the gap junctions.

        xi:
            The strength of the nanotubes.

        x:
            The initial concentrations, one value or one per node in node order, or `None` for values drawn uniformly
            between 0 and 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the default network and of the initial concentrations.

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
        - Mihailović et al. 2023
    """

    _topics = ('network', 'cell communication', 'gap junctions', 'nanotubes', 'stability', 'ode')

    @staticmethod
    def _get_exchange(s: SimpleNamespace, member: SimpleNamespace, other: SimpleNamespace) -> Expression:
        """Return the exchange of a cell with a neighbour.

        It runs through their gap junction and the nanotube between them, with the coefficients `g` and `xi` of the
        exchange.
        """
        exchange: Expression = s.get_value('g') * (other.x - member.x) + s.get_value('xi') * other.x
        return exchange

    @staticmethod
    def _exchange(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the exchange of the two cells at the ends of a link, each with the other."""
        get_exchange = NanotubeGapJunctionExchangeSystem._get_exchange
        target, source = s.get_value('cells', at='target'), s.get_value('cells', at='source')
        return [
            DynamicLaw(target=target.x, rate=get_exchange(s, target, source)),
            DynamicLaw(target=source.x, rate=get_exchange(s, source, target)),
        ]

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        alpha: float = 1.0,
        beta: float = 10.0,
        g: float = 0.1,
        xi: float = 0.0,
        x: float | Sequence[float] | None = None,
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
        self.alpha = alpha
        self.beta = beta
        self.g = g
        self.xi = xi
        self.x = x

    def _build_system(self) -> System:
        """Return the intercellular exchange of a substance on a network."""
        graph = self.graph
        rng = check_random_state(self.random_state)
        if graph is None:
            graph = nx.random_partition_graph([10] * 10, 0.297, 0.0033, seed=int(rng.integers(2**31)))
        size = graph.number_of_nodes()
        initial = (
            rng.uniform(0.0, 1.0, size)
            if self.x is None
            else np.broadcast_to(np.asarray(self.x, dtype=float), size).copy()
        )
        cells = ExchangingCellElement(
            'cells',
            x=initial,
            space=NetworkSpace(graph),
        )
        exchange = Interaction(
            'exchange',
            space=CellSpace(kind='edges'),
            laws=NanotubeGapJunctionExchangeSystem._exchange,
            constants={'g': self.g, 'xi': self.xi},
        )
        metabolism = MetabolismInteraction('metabolism', target='cells', alpha=self.alpha, beta=self.beta)
        return System(
            self.label,
            components=[cells, metabolism, exchange],
        )


SYSTEM = 'nanotube_gap_junction_exchange'

graph = nx.random_partition_graph([10] * 10, 0.297, 0.0033, seed=1)
adjacency = nx.to_numpy_array(graph)
laplacian = np.diag(adjacency.sum(axis=1)) - adjacency


def leading_rate(xi):
    """Return the largest eigenvalue of the linearised exchange around the state without substance."""
    return np.linalg.eigvalsh(xi * adjacency - 0.1 * laplacian).max() - 1.0 / 10.0


critical = brentq(leading_rate, 0.0, 1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    NanotubeGapJunctionExchangeSystem(graph=graph, xi=1.2 * critical, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# Distance to instability
# -----------------------
# Around the state without substance, the exchange is linear with the Jacobian `-alpha / beta + xi A - g L`. Its
# leading eigenvalue should cross zero at `xi_crit`, and the total substance should decay below it and grow above it at
# that rate, as in the idealized, stable, critical, and unstable cases of Mihailović et al.

strengths = np.linspace(0.0, 1.5 * critical, 31)
fig, (spectrum, totals) = plt.subplots(1, 2, figsize=(10, 4))
spectrum.plot(strengths, [leading_rate(xi) for xi in strengths])
spectrum.axhline(0.0, color='gray', linewidth=0.8)
spectrum.axvline(critical, color='black', linestyle=':', label=f'xi_crit = {critical:.4f}')
spectrum.set_xlabel('nanotube strength xi')
spectrum.set_ylabel('leading eigenvalue of the Jacobian')
spectrum.set_title('Distance to instability')
spectrum.legend()
for share in (0.0, 0.8, 1.0, 1.2):
    run = (
        NanotubeGapJunctionExchangeSystem(graph=graph, xi=share * critical, x=0.01, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(201) * 0.5)
    )
    totals.semilogy(run.times, run.get_values('cells.x').sum(axis=1), label=f'xi = {share} xi_crit')
totals.set_xlabel('time')
totals.set_ylabel('total substance')
totals.set_title('Decay below and growth above the threshold')
totals.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the substance dies out below the nanotube threshold and grows
# above it, and the exchange follows the previous element that wrote it with the graph Laplacian.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


class _DegreeCellElement(ExchangingCellElement):
    """Cells that also hold the degree of their node."""

    def __init__(self, label, *, x=0.0, degree=0.0, space=None):
        super().__init__(label, x=x, space=space)
        self.degree = degree


class _PreviousExchangeInteraction(Interaction):
    """Metabolism and exchange in one law through the graph Laplacian, as before the coupling interaction."""

    def __init__(self, label, *, target: Role, alpha=1.0, beta=10.0, g=0.1, xi=0.0):
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta
        self.g = g
        self.xi = xi

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the metabolism of the substance and its exchange through gap junctions and nanotubes."""
        super()._prepare(context)
        s, p = context.get_value(self.target), context
        exchange = (p.get_value('g') + p.get_value('xi')) * graph_laplacian(s.x) + p.get_value('xi') * s.degree * s.x
        self.laws_ = [DynamicLaw(target=s.x, rate=-p.get_value('alpha') * hill(s.x, p.get_value('beta')) + exchange)]


check_system(NanotubeGapJunctionExchangeSystem(graph=graph, xi=1.2 * critical, random_state=0))

regular = nx.random_regular_graph(4, 30, seed=0)
threshold = 1.0 / (10.0 * 4)
final = {}
for share in (0.8, 1.2):
    built = NanotubeGapJunctionExchangeSystem(graph=regular, xi=share * threshold, x=0.1, random_state=0).prepare()
    final[share] = built.system_.prepare().simulate(horizon=_frames(200, 0.5)).get_values('cells.x')[-1].mean()
assert final[0.8] < 0.01
assert final[1.2] > 10

for xi in (0.0, 0.01):
    built = NanotubeGapJunctionExchangeSystem(xi=xi, random_state=0).prepare().system_
    field = built.components[0]
    degrees = np.array([field.space.graph.degree[node] for node in field.space.graph.nodes], dtype=float)
    params = built.get_params()
    previous = System(
        components=[
            _DegreeCellElement('cells', x=field.x, degree=degrees, space=field.space),
            _PreviousExchangeInteraction(
                'exchange',
                target='cells',
                alpha=params['metabolism__alpha'],
                beta=params['metabolism__beta'],
                g=params['exchange__g'],
                xi=params['exchange__xi'],
            ),
        ],
    )
    found = built.prepare().simulate(horizon=_frames(100, 0.5)).get_values('cells.x')
    expected = previous.prepare().simulate(horizon=_frames(100, 0.5)).get_values('cells.x')
    assert np.abs(found - expected).max() < 1e-10
