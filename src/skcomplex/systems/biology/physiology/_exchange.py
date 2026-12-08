"""Intercellular exchange of substances in a closed contour and on networks.

The substances pass between cells in a closed contour and on networks of junctions.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import hill, shift_member
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state


class ContourCellElement(Element):
    """Logistic cell of a closed contour that takes up molecules of the next cell.

    It takes up the signalling molecules of the next cell through a power map.

    `ContourUptakeInteraction` iterates `x_i <- (1 - c_i) r x_i (1 - x_i) + c_i x_{i+1}^{p_i}`, where the logistic map
    is the intracellular dynamics, `c_i` the share of the exchange with the environment between the cells, and `p_i`
    the affinity of the cell for the uptake, both held by the interaction with one value per cell. The last cell of the
    contour takes up from the first.

    Args:
        label:
            The label of the group of cells.

        x:
            The initial concentration of signalling molecules in the cell, between 0 and 1.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.physiology import ContourCellElement
        >>> ContourCellElement('cells').x
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ExchangingCellElement(Element):
    """Cells that metabolize a substance and exchange it with their neighbours.

    Args:
        label:
            The label of the field of cells.

        x:
            The initial concentration of the substance.

        space:
            The space whose sites hold one member each, or `None` for one member.

    Examples:
        >>> from skcomplex.systems.biology.physiology import ExchangingCellElement
        >>> ExchangingCellElement('cells', x=0.2).x
        0.2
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

    Examples:
        >>> from skcomplex.systems.biology.physiology import MetabolismInteraction
        >>> MetabolismInteraction('metabolism', target='cells', beta=5.0).beta
        5.0
    """

    _law_classes = (RateLaw,)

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
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        self.laws_ = [RateLaw(s.x, -context.alpha * hill(s.x, context.beta))]


class ContourUptakeInteraction(Interaction):
    """Uptake of every cell of a contour from the next cell.

    It is `x_i <- (1 - c_i) r x_i (1 - x_i) + c_i x_{i+1}^p_i`, with the growth rate `r` of the logistic map.

    It is the map form of coupling to the next member of the group, with the power `x_{i+1}^{p_i}` of the next cell
    combined with the logistic map of the cell. The last cell of the contour takes up from the first.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of cells.

        r:
            The growth rate of the logistic map of a cell.

        c:
            The coupling of every cell to the next one.

        p:
            The affinity of every cell for the uptake of signalling molecules.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.physiology import ContourCellElement, ContourUptakeInteraction
        >>> cells = ContourCellElement('cells', x=np.array([0.25, 1.0]), n_members=2)
        >>> uptake = ContourUptakeInteraction('uptake', target='cells', c=0.5)
        >>> system = System(elements=[cells], interactions=[uptake]).prepare()
        >>> system.simulate(horizon=1).get_values('cells.x')[-1].round(4).tolist()
        [0.7344, 0.25]
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 2.5,
        c: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.1,
        p: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r = r
        self.c = c
        self.p = p

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the logistic map of every cell mixed with the power uptake from the next cell.

        Args:
            context:
                The namespace of the group of cells.
        """
        super()._prepare(context)
        member = context.target
        uptake = shift_member(member.x, 1) ** context.p * SR(1)
        mixed = (1 - context.c) * context.r * member.x * (1 - member.x) + context.c * uptake
        self.laws_: list[BaseLaw] = [UpdateLaw(member.x, mixed)]


class ClosedContourCellExchangeSystem(BaseSystem):
    """The exchange of signalling molecules between logistic cells.

    The cells are arranged in a closed contour.

    Every cell runs the logistic map on its concentration and takes up a share `c_i` of its next state from the next
    cell through the power map `x_{i+1}^{p_i}`, `x_i <- (1 - c_i) r x_i (1 - x_i) + c_i x_{i+1}^{p_i}`. Mihailović et
    al. show that an equilibrium is asymptotically stable for every coupling when every `x_i` lies in `((r - 1) / 2r, (r
    + 1) / 2r)` and above `p_{i-1}^(1 / (1 - p_{i-1}))`. In this domain the cells synchronize to a common concentration,
    and a chaotic environment, `r` near 4, desynchronizes them. The system has the concentrations `cells.x`, cell `i +
    1` next to cell `i`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_cells:
            The number of cells of the contour.

        r:
            The logistic parameter of every cell.

        c:
            The coupling of every cell to the next, one value or one per cell.

        p:
            The affinity of every cell for the uptake, one value or one per cell.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial concentrations, uniform between 0.2 and 0.8.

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

    Examples:
        >>> from skcomplex.systems.biology.physiology import ClosedContourCellExchangeSystem
        >>> ClosedContourCellExchangeSystem(n_cells=5, random_state=0).prepare().system_.elements[0].n_members
        5
    """

    _horizon = np.arange(201.0)

    _topics = ('map', 'logistic', 'coupled maps', 'ring', 'synchronization', 'cell communication')

    def __init__(
        self,
        *,
        n_cells: int = 8,
        r: float = 2.5,
        c: float | Sequence[float] = 0.1,
        p: float | Sequence[float] = 0.5,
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
        self.r = r
        self.c = c
        self.p = p

    def _build_system(self) -> System:
        """Return the exchange of signalling molecules between logistic cells."""
        rng = check_random_state(self.random_state)
        cells = ContourCellElement(
            'cells',
            x=rng.uniform(0.2, 0.8, self.n_cells),
            n_members=self.n_cells,
        )
        uptake = ContourUptakeInteraction(
            'uptake',
            target='cells',
            r=self.r,
            c=np.broadcast_to(np.asarray(self.c, dtype=float), self.n_cells).copy(),
            p=np.broadcast_to(np.asarray(self.p, dtype=float), self.n_cells).copy(),
        )
        return System(self.label, elements=[cells], interactions=[uptake])


class NanotubeGapJunctionExchangeSystem(BaseSystem):
    """The intercellular exchange of a substance on a network.

    It runs through gap junctions and tunnelling nanotubes.

    Every cell metabolizes the substance at the Michaelis-Menten rate `alpha x / (beta + x)` and exchanges it with its
    neighbours, by diffusion `g (x_j - x_i)` through gap junctions and by the transfer `xi x_j` through nanotubes. The
    state without substance is stable while the largest eigenvalue of `xi A - g L` stays below `alpha / beta`, where `A`
    is the adjacency and `L` the Laplacian of the network. Past the threshold `xi_crit` the nanotubes destabilize the
    communication and the concentrations grow. On a regular graph of degree `k`, `xi_crit = alpha / (beta k)`. The
    system has the concentrations `cells.x`, one value per node.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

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

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.biology.physiology import NanotubeGapJunctionExchangeSystem
        >>> system = NanotubeGapJunctionExchangeSystem(graph=nx.cycle_graph(6), xi=0.01, random_state=0)
        >>> system.prepare().system_.elements[0].x.size
        6
    """

    _horizon = np.arange(201) * 0.5

    _topics = ('network', 'cell communication', 'gap junctions', 'nanotubes', 'stability', 'ode')

    @staticmethod
    def _get_exchange(s: SimpleNamespace, member: SimpleNamespace, other: SimpleNamespace) -> Expression:
        """Return the exchange of a cell with a neighbour.

        It runs through their gap junction and the nanotube between them, with the coefficients `g` and `xi` of the
        exchange.
        """
        exchange: Expression = s.g * (other.x - member.x) + s.xi * other.x
        return exchange

    @staticmethod
    def _exchange(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the exchange of the two cells at the ends of a link, each with the other."""
        get_exchange = NanotubeGapJunctionExchangeSystem._get_exchange
        return [
            RateLaw(s.target.x, get_exchange(s, s.target, s.source)),
            RateLaw(s.source.x, get_exchange(s, s.source, s.target)),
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
            roles={'nodes': 'cells'},
            laws=NanotubeGapJunctionExchangeSystem._exchange,
            along='edges',
            params={'g': self.g, 'xi': self.xi},
        )
        metabolism = MetabolismInteraction('metabolism', target='cells', alpha=self.alpha, beta=self.beta)
        return System(
            self.label,
            elements=[cells],
            interactions=[metabolism, exchange],
        )
