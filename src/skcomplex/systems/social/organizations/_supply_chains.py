"""Supply chain systems: Namrata's Family.

It is the diffusion of good working conditions from buyers to suppliers.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, runtime_checkable

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.spaces import NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state


@runtime_checkable
class SupplierView(AgentViewProtocol, Protocol):
    """View of a firm of the supply chain diffusion system.

    Its states are attributes.
    """

    adopted: float
    inflow: float
    outflow: float


class SupplierElement(Element):
    """Firm of a supply chain, a buyer or a factory.

    It holds the value of the goods that flow into and out of it.

    Args:
        label:
            The label of the firm or the group.

        adopted:
            Whether the firm has adopted good working conditions.

        inflow:
            The total value `w_->i` of the goods that flow into the firm from its suppliers.

        outflow:
            The total value `w_j->` of the goods that flow out of the firm to its buyers.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.organizations import SupplierElement
        >>> SupplierElement('factory', outflow=6.0).outflow
        6.0
    """

    _visual = ('agents', {'color_by': 'adopted', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        adopted: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        inflow: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        outflow: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.adopted = adopted
        self.inflow = inflow
        self.outflow = outflow


class SupplyChainDiffusionSystem(BaseSystem):
    """Chesney's Namrata's Family.

    Buyers push good working conditions down their supply network. Goods flow from suppliers to buyers along the
    weighted edges of a directed network, `w_ji` from `j` to `i`. A buyer `i` that has adopted forces a supplier `j` to
    adopt when it is less beholden to the supplier than the supplier is to it,
    `V_ij = w_ji / w_->i < V_ji = w_ji / w_j->`, where `w_->i` is the total value that flows into `i` and `w_j->` the
    total value that flows out of `j`, with a strict inequality since factories resist by default (Chesney 2021 sections
    4.9 and 4.10). A seed group of buyers adopts at the start, and in every time period the firms that adopted in the
    previous one push their suppliers. Since the condition reads `w_->i > w_j->`, a buyer with a single supplier never
    forces it, so diffusion needs buyers with two or more suppliers (section 4.11). The default network has `n_buyers`
    buyers and `n_factories` factories, every factory supplying one to three random firms listed before it with values
    from 1 to 10.

    The system has the group `firms` on the nodes of the network.

    `simulate()` runs to time 10 by default, in frames at the default spacing of its form.

    Args:
        graph:
            A NetworkX directed graph of the supply network with the values of the goods as the edge attribute
            `weight`, or `None` for a random network.

        n_buyers:
            The number of buyers, the first nodes, of the default network.

        n_factories:
            The number of factories of the default network.

        n_seeds:
            The number of the first nodes that adopt at the start.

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
        - Chesney 2021
        - Gold, Chesney, Gruchmann, and Trautrims 2020

    Examples:
        >>> from skcomplex.systems.social.organizations import SupplyChainDiffusionSystem
        >>> SupplyChainDiffusionSystem(n_factories=10, random_state=0).prepare().system_.elements[0].n_members
        13
    """

    _horizon = 10

    _topics = ('agents', 'network', 'supply chains', 'diffusion', 'labour standards')

    def __init__(
        self,
        *,
        graph: object = None,
        n_buyers: int = 3,
        n_factories: int = 40,
        n_seeds: int = 2,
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
        self.n_buyers = n_buyers
        self.n_factories = n_factories
        self.n_seeds = n_seeds

    @staticmethod
    def _adopt(firm: SupplierView, system: SystemViewProtocol) -> float:
        """Return 1 for a firm that has adopted or can be forced, and 0 otherwise.

        A firm can be forced when an adopting buyer has the power to force it. A buyer `i` forces its supplier `j` when
        `V_ij = w_ji / w_->i` is below `V_ji = w_ji / w_j->`, that is when the inflow of the buyer exceeds the outflow
        of the supplier.
        """
        del system
        if firm.adopted:
            return 1.0
        buyers = [item for item in firm.get_neighbors() if isinstance(item, SupplierView)]
        return float(any(buyer.adopted and buyer.inflow > firm.outflow for buyer in buyers))

    @staticmethod
    def _spread(system: SystemViewProtocol) -> None:
        """Set every firm that has adopted or can be forced to adopt, from the adoptions at the start of the step."""
        firms = [firm for firm in system.get_agents('target') if isinstance(firm, SupplierView)]
        adopted = [SupplyChainDiffusionSystem._adopt(firm, system) for firm in firms]
        for firm, value in zip(firms, adopted, strict=True):
            firm.adopted = value

    @staticmethod
    def _supply_network(buyers: int, factories: int, rng: np.random.Generator) -> nx.DiGraph:
        """Return a random supply network.

        Its edges go from supplier to buyer, weighted by the value of the goods.
        """
        graph = nx.DiGraph()
        graph.add_nodes_from(range(buyers + factories))
        for factory in range(buyers, buyers + factories):
            clients = rng.choice(factory, min(factory, int(rng.integers(1, 4))), replace=False)
            for client in clients.tolist():
                graph.add_edge(factory, client, weight=float(rng.integers(1, 11)))
        return graph

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        network = self._supply_network(self.n_buyers, self.n_factories, rng) if self.graph is None else self.graph
        if not isinstance(network, nx.DiGraph):
            network = nx.DiGraph(network)
        nodes = list(network.nodes)
        adopted = np.zeros(len(nodes))
        adopted[: self.n_seeds] = 1.0
        firms = SupplierElement(
            'firms',
            adopted=adopted,
            inflow=[float(network.in_degree(node, weight='weight')) for node in nodes],
            outflow=[float(network.out_degree(node, weight='weight')) for node in nodes],
            n_members=len(nodes),
        )
        adoption = Interaction('adoption', roles={'target': 'firms'}, laws=lambda s: [UpdateLaw(s, self._spread)])
        return System(self.label, elements=[firms], interactions=[adoption], space=NetworkSpace(network))
