"""
# Namrata's Family

Chesney models the diffusion of good working conditions through a garment supply network. A buyer can force a
supplier to adopt them when the supplier needs the buyer more than the buyer needs the supplier, measured by the share
of each one's business that flows between them. Starting from a seed group of buyers, adoption spreads down the
network until it meets suppliers strong enough to resist.
"""

# %%
# Three buyers and 40 factories form a random supply network, and two buyers adopt at the start. The default
# blueprint shows the adoption of every firm on the network.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, check_random_state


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
    """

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
        adoption = Interaction(
            'adoption',
            roles={'target': 'firms'},
            laws=lambda s: [DynamicLaw(target=s, update=self._spread)],
        )
        return System(self.label, elements=[firms], interactions=[adoption], space=NetworkSpace(network))


SYSTEM = 'supply_chain_diffusion'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = SupplyChainDiffusionSystem(random_state=0).prepare().simulate(horizon=10, observers=[observer])

# %%
# Adoption over time and who resists
# ----------------------------------
# Adoption should spread one tier of suppliers per period and stop. A supplier resists when its outflow, the size of
# its business, is at least the inflow of each of its adopting buyers, so the firms that never adopt should be the
# larger suppliers.

adopted = [trajectory.get_agents('firms', frame).values['adopted'].sum() for frame in range(len(trajectory.times))]
final = trajectory.get_agents('firms', len(trajectory.times) - 1).values
fig, (spread, sizes) = plt.subplots(1, 2, figsize=(10, 4))
spread.step(trajectory.times, adopted, where='post')
spread.set_xlabel('time period')
spread.set_ylabel('firms with good conditions')
spread.set_title('Diffusion from the seed group')
factories = np.arange(final['adopted'].size) >= 3
for value, name in ((1.0, 'adopted'), (0.0, 'resisted')):
    chosen = factories & (final['adopted'] == value)
    sizes.hist(final['outflow'][chosen], bins=10, alpha=0.6, label=name)
sizes.set_xlabel('outflow of the factory')
sizes.set_ylabel('factories')
sizes.set_title('Larger factories resist')
sizes.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, a buyer forces only the suppliers beholden to it and never
# a single one, and adoption spreads from the seeds one tier per period until it stops.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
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


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with a fixed random state and its tuned settings."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _network(edges, size):
    """Return a supply network of nodes `0` to `size - 1` with weighted edges from supplier to buyer."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(size))
    graph.add_weighted_edges_from(edges)
    return graph


check_system(SupplyChainDiffusionSystem(random_state=0))

graph = _network([(1, 0, 2), (2, 0, 6), (1, 3, 4), (2, 3, 1), (4, 1, 1)], 5)
forced = _run(SupplyChainDiffusionSystem(graph=graph, n_seeds=1, random_state=0), 3)
np.testing.assert_array_equal(_values(forced, 'firms', 'adopted', 1), [1.0, 1.0, 1.0, 0.0, 0.0])
np.testing.assert_array_equal(_values(forced, 'firms', 'adopted'), [1.0, 1.0, 1.0, 0.0, 0.0])

single = _run(SupplyChainDiffusionSystem(graph=_network([(1, 0, 5)], 2), n_seeds=1, random_state=0), 3)
np.testing.assert_array_equal(_values(single, 'firms', 'adopted'), [1.0, 0.0])

spread = _run(SupplyChainDiffusionSystem(random_state=0), 10)
adopters = [_values(spread, 'firms', 'adopted', frame).sum() for frame in range(11)]
assert adopters[0] == 2.0
assert np.all(np.diff(adopters) >= 0)
assert adopters[-1] > adopters[1] > adopters[0]
assert adopters[-1] == adopters[-2]
