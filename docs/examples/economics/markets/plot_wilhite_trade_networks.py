"""
# Wilhite trade networks

Traders with random bundles of two goods barter with their neighbours on a network, each step with the neighbour whose
marginal rate of substitution differs the most, while both gain. On a small world of ten groups of traders, chained by
shared end traders and a few long links, trade drives every trader towards one price. The view shows the spread of the
logarithms of the traders' rates falling towards zero.
"""

# %%
# The example builds `WilhiteTradeNetworksSystem` with 200 traders in ten groups of 20 on a small world with five long
# links, and bundles of up to 100 units of each good. The blueprint shows the observable `dispersion`, the standard
# deviation of the logarithms of the rates, above the units traded in each step, over the whole run of 60 steps.

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.matching import MatchingInteraction
from shared.general.matching.types import Match
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import transfer
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol, Pairing
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

TOPOLOGIES = ('complete', 'isolated', 'linked', 'small_world')
GOODS = ('good1', 'good2')


@runtime_checkable
class BarterTraderView(AgentViewProtocol, Protocol):
    """Barter trader as the rules see it.

    It holds its holdings `good1` and `good2`, its rate `mrs`, `links`, and `partners`.
    """

    good1: float
    good2: float
    mrs: float
    links: float
    partners: float


class BarterTraderElement(Element):
    """Trader with a bundle of two goods and the Cobb-Douglas utility `good1 good2`.

    It records its rate. Its marginal rate of substitution `good2 / good1` is the price of the first good, in units of
    the second, at which it is indifferent to trade. Every step it records the rate of its current bundle.

    Args:
        label:
            The label of the agent or group.

        good1:
            The holding of the first good.

        good2:
            The holding of the second good.

        mrs:
            The marginal rate of substitution of the bundle.

        links:
            The number of trading partners the trader can search.

        partners:
            The number of partners that can match with the trader in a step, without limit.

        values:
            Further values by name, such as the `node` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The network whose nodes hold the members, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        good1: Annotated[object, RealSet.open(0, oo)] = 10.0,
        good2: Annotated[object, RealSet.open(0, oo)] = 10.0,
        mrs: Annotated[object, RealSet.open(0, oo)] = 1.0,
        links: Annotated[object, NN] = 0.0,
        partners: object = math.inf,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.good1 = good1
        self.good2 = good2
        self.mrs = mrs
        self.links = links
        self.partners = partners

    @staticmethod
    def is_partner(trader: object, other: object) -> bool:
        """Return whether another trader is a trading partner of a trader.

        A partner is a neighbour on the trade network.

        Args:
            trader:
                The trader that searches.

            other:
                Another trader.

        Returns:
            partner:
                Whether the other trader is in a node next to the trader's node.
        """
        if not isinstance(trader, BarterTraderView) or not isinstance(other, BarterTraderView):
            return False
        return other.id != trader.id and other.location in trader.get_neighbor_cells()

    @staticmethod
    def get_rate_gap(trader: object, other: object) -> float:
        """Return the gap between the logarithms of the rates of substitution.

        The rates are those of a trader and a trading partner. The gap is minus infinity for a trader that is not a
        partner, so a trader takes a partner whenever it has one.

        Args:
            trader:
                The trader that searches.

            other:
                Another trader.

        Returns:
            gap:
                The absolute difference of the logarithms of the two rates.
        """
        if not BarterTraderElement.is_partner(trader, other):
            return -math.inf
        if not isinstance(trader, BarterTraderView) or not isinstance(other, BarterTraderView):
            return -math.inf
        return abs(math.log(other.good2 / other.good1) - math.log(trader.good2 / trader.good1))


class BilateralBarterInteraction(MatchingInteraction[SystemView]):
    """Barter in which every trader trades with the neighbour it matched.

    A greedy matching pairs every trader, in random order, with the neighbour whose marginal rate of substitution
    differs the most in logarithm, and a neighbour takes any number of partners. The score of a trader that is not a
    neighbour is minus infinity, and a trader without neighbours trades with no one. Each pair trades single units of
    the first good at the price `(g2 + g2') / (g1 + g1')` of their pooled bundles, which lies between their rates, while
    the trade raises the utility of both. Besides the reporters of a matching, the reporters `trades` and `searches`
    count the units traded and the neighbours searched in a step.

    Args:
        label:
            The label of the interaction.

        requesters:
            The path of the group of traders that search for a partner.

        providers:
            The path of the group of traders that can be found, the same group.

        rule:
            The name of the algorithm that pairs the traders, such as `'partner'`, as in `MatchingInteraction`.

        rule_params:
            The settings of the rule, such as `{'candidates': 'local', 'value': 'provider'}`, or `None`.

        reserve:
            The state with the reserve value of both sides, missing for traders, which then accept any partner.

        quantity:
            The states of the partners a requester wants and a provider takes, one and without limit for traders.

        cap:
            The state of a requester with the most value it can give, missing for traders.

        transfers:
            The states every match moves, none for traders, whose trades move the goods.

        phase:
            The phase the barter runs in, or `None` for the default phase.

        on_match:
            A function of every match, run after the trade with the keyword arguments of `MatchingInteraction`, or
            `None`.

        units:
            The most units one pair trades in a step.
    """

    _reports: ClassVar[tuple[str, ...]] = (*MatchingInteraction._reports, 'trades', 'searches')

    def __init__(
        self,
        label: str,
        *,
        requesters: Role,
        providers: Role,
        rule: str | Pairing = 'random-search',
        rule_params: Mapping[str, object] | None = None,
        reserve: str | tuple[str, str] = 'reserve',
        quantity: str | tuple[str, str] = 'quantity',
        cap: str = 'cap',
        transfers: Sequence[tuple[str, int]] = (),
        phase: str | None = None,
        on_match: Callable[..., None] | None = None,
        units: Annotated[int, NN] = 100,
    ) -> None:
        super().__init__(
            label,
            requesters=requesters,
            providers=providers,
            rule=rule,
            rule_params=rule_params,
            reserve=reserve,
            quantity=quantity,
            cap=cap,
            transfers=transfers,
            phase=phase,
            on_match=on_match,
        )
        self.units = units

    @staticmethod
    def _barter(first: BarterTraderView, second: BarterTraderView, units: int) -> int:
        """Trade single units of the first good at the bundle price while both gain.

        It returns the units.
        """
        buyer, seller = (first, second) if first.good2 * second.good1 > second.good2 * first.good1 else (second, first)
        price = (buyer.good2 + seller.good2) / (buyer.good1 + seller.good1)
        traded = 0
        while traded < units:
            buyer_gains = (buyer.good1 + 1) * (buyer.good2 - price) > buyer.good1 * buyer.good2
            seller_gains = (seller.good1 - 1) * (seller.good2 + price) > seller.good1 * seller.good2
            if not (buyer_gains and seller_gains):
                break
            transfer(seller, buyer, 1.0, 'good1')
            transfer(buyer, seller, price, 'good2')
            traded += 1
        return traded

    def _settle(self, match: Match, system: SystemView) -> None:
        """Trade along a pair of partners, count the units traded, and settle the match."""
        first, second, _, _ = match
        if not isinstance(first, BarterTraderView) or not isinstance(second, BarterTraderView):
            super()._settle(match, system)
            return
        if BarterTraderElement.is_partner(first, second):
            traded = self._barter(first, second, int(system.get_parameter('units')))
            system.storage['trades'] = self._get_trades(system) + traded
        super()._settle(match, system)

    @staticmethod
    def _get_trades(system: SystemView) -> float:
        """Return the units traded so far in the step, kept in the storage of the barter."""
        trades = system.storage.get('trades')
        return float(trades) if isinstance(trades, int | float) else 0.0

    def _match(self, system: SystemView) -> None:
        """Pair and trade, and report the units traded and the neighbours searched.

        The report comes besides the matching reporters.

        Args:
            system:
                The system view of the interaction.
        """
        system.storage['trades'] = 0.0
        super()._match(system)
        system.report('trades', self._get_trades(system))
        traders = cast(list[BarterTraderView], system.get_agents('requesters'))
        system.report('searches', float(sum(trader.links for trader in traders)))


def _get_utility(agent: object) -> float:
    """Return the Cobb-Douglas utility of the bundle of a trader."""
    return math.prod(float(getattr(agent, good)) for good in GOODS)


def _log_spread(rates: object) -> float:
    """Return the standard deviation of the log marginal rates of substitution."""
    return float(np.std(np.log(np.asarray(rates, dtype=float))))


OBSERVABLES = (
    Observable('dispersion', group='traders', variable='mrs', kind=_log_spread),
    Observable('utility', _get_utility, group='traders'),
)


class WilhiteTradeNetworksSystem(BaseSystem):
    """Wilhite's bilateral barter of two goods among traders on a trade network.

    The network is one of four. Traders start with random bundles of two goods and the utility `good1 good2`. Every
    step, each trader searches its neighbours and trades with the one whose marginal rate of substitution differs the
    most, single units at a price between their rates, while both gain. Trade drives the rates of every connected set of
    traders towards one price. On the complete network every trader searches every other, so it needs the most searches,
    and traders crowd onto the most extreme partners, so prices converge slowly. Isolated groups settle on different
    prices. Groups chained by shared end traders, or a small world with some long links, bring the prices together with
    far fewer searches.

    The system has the group `traders` on the network, the reporters `barter.trades` and `barter.searches`, and the
    observables `dispersion`, the spread of the logarithms of the rates, and `utility`, the mean utility.

    Args:
        n_agents:
            The number of traders.

        topology:
            `'complete'`, `'isolated'` groups, groups `'linked'` in a ring by shared end traders, or `'small_world'`,
            the linked groups with random long links.

        n_groups:
            The number of groups of the isolated, linked, and small-world networks.

        shortcuts:
            The number of random long links between groups of the small world.

        endowment:
            The largest initial holding of each good, drawn uniformly from 1 to it.

        units:
            The most units one pair trades in a step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        ValueError:
            The topology is unknown.

    References:
        - Wilhite 2001
        - Gooding 2019
    """

    _topics = ('barter', 'trade', 'network', 'small world', 'agents')

    def __init__(
        self,
        *,
        n_agents: int = 500,
        topology: str = 'small_world',
        n_groups: int = 10,
        shortcuts: int = 5,
        endowment: float = 100.0,
        units: int = 100,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.n_agents = n_agents
        self.topology = topology
        self.n_groups = n_groups
        self.shortcuts = shortcuts
        self.endowment = endowment
        self.units = units

    def _check(self) -> None:
        """Raise an error for a topology the system cannot take.

        Raises:
            ValidationError:
                The topology is unknown, named in the message.
        """
        super()._check()
        if self.topology not in TOPOLOGIES:
            error_msg = f'The topology of the system {self.label!r} must be one of {TOPOLOGIES}, not {self.topology!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _trade_network(
        topology: str,
        n_agents: int,
        n_groups: int,
        shortcuts: int,
        rng: np.random.Generator,
    ) -> nx.Graph:
        """Return the trade network of one of Wilhite's four topologies.

        Its nodes are numbered from zero.
        """
        if topology == 'complete':
            return nx.complete_graph(n_agents)
        groups = np.array_split(np.arange(n_agents), n_groups)
        graph = nx.Graph()
        graph.add_nodes_from(range(n_agents))
        for members in groups:
            graph.add_edges_from((int(a), int(b)) for index, a in enumerate(members) for b in members[index + 1 :])
        if topology == 'isolated':
            return graph
        for index, members in enumerate(groups):
            following = groups[(index + 1) % n_groups]
            graph.add_edges_from((int(members[-1]), int(other)) for other in following if other != members[-1])
        if topology == 'linked':
            return graph
        for _ in range(shortcuts):
            first, second = rng.choice(n_groups, size=2, replace=False)
            graph.add_edge(int(rng.choice(groups[first])), int(rng.choice(groups[second])))
        return graph

    @staticmethod
    def _appraise(system: SystemView) -> None:
        """Set the marginal rate of substitution `good2 / good1` of the bundle of every trader."""
        for trader in cast(list[BarterTraderView], system.get_agents('target')):
            trader.mrs = trader.good2 / trader.good1

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        graph = self._trade_network(self.topology, self.n_agents, self.n_groups, self.shortcuts, rng)
        goods = rng.integers(1, int(self.endowment) + 1, size=(2, self.n_agents)).astype(float)
        space = NetworkSpace(graph)
        traders = BarterTraderElement(
            'traders',
            good1=goods[0],
            good2=goods[1],
            mrs=goods[1] / goods[0],
            links=np.array([graph.degree(node) for node in range(self.n_agents)], dtype=float),
            values={'node': np.arange(self.n_agents)},
            n_members=self.n_agents,
            space=space,
        )
        return System(
            self.label,
            elements=[traders],
            interactions=[
                Interaction(
                    'appraisal',
                    roles={'target': 'traders'},
                    laws=lambda s: [UpdateLaw(s, WilhiteTradeNetworksSystem._appraise)],
                ),
                BilateralBarterInteraction(
                    'barter',
                    requesters='traders',
                    providers='traders',
                    rule='partner',
                    rule_params={'choice': 'score', 'score': BarterTraderElement.get_rate_gap, 'value': 'provider'},
                    quantity=('quantity', 'partners'),
                    units=self.units,
                ),
            ],
            space=space,
        )


SYSTEM = 'wilhite_trade_networks'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/dispersion', name='price dispersion', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(
            origin='/reporters',
            contents=['/reporters/barter.trades'],
            name='units traded',
            axis_x=rrb.TimeAxis(view_range=whole_run),
        ),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = WilhiteTradeNetworksSystem(n_agents=200, topology='small_world', n_groups=10, shortcuts=5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(horizon=60, observers=[observer])

# %%
# Prices against searches
# -----------------------
# Wilhite (2001) compared the four networks by how close they bring the traders' rates and how many searches they
# need. Isolated groups settle on different prices, so their dispersion stalls. On the complete network every trader
# searches all the others each step, and the traders all chase the few most extreme partners, so the price spreads
# slowly, as Gooding (2019) notes of perfect information. The linked groups and the small world should reach the lowest
# dispersion with a tenth of the searches of the complete network.

fig, ax = plt.subplots(figsize=(7, 4.5))
for topology in ('isolated', 'linked', 'small_world', 'complete'):
    network = WilhiteTradeNetworksSystem(
        n_agents=200,
        topology=topology,
        n_groups=10,
        shortcuts=5,
        random_state=0,
    )
    run = network.prepare().simulate(horizon=40)
    trajectory = run
    searches = np.concatenate([[0.0], np.cumsum(trajectory.get_values('barter.searches')[1:])])
    ax.loglog(searches[1:], trajectory.get_values('dispersion')[1:], label=topology)
ax.set_xlabel('cumulative searches')
ax.set_ylabel('dispersion of log rates of substitution')
ax.set_title('Small worlds unify prices with few searches')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, isolated groups keep different prices while a small world unifies them with a
# fraction of the searches of a complete network and keeps the goods, and an unknown topology is rejected.

check_system(WilhiteTradeNetworksSystem(n_agents=200, topology='small_world', n_groups=10, shortcuts=5, random_state=0))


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


def _run_observed(system, until, observables=()):
    """Return the trajectory of a system run with a fixed random state and observables."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(until)


def _barter(topology):
    """Return the trajectory of Wilhite's barter of 100 traders in 5 groups on one topology."""
    traders = (
        WilhiteTradeNetworksSystem(n_agents=100, topology=topology, n_groups=5, shortcuts=3, random_state=1)
        .prepare()
        .system_
    )
    return _run_observed(traders, 30, WilhiteTradeNetworksSystem(random_state=0).prepare().observables_)


isolated, small_world, complete = (_barter(topology) for topology in ('isolated', 'small_world', 'complete'))
assert small_world.get_values('dispersion')[-1] < 0.1
assert isolated.get_values('dispersion')[-1] > 2 * small_world.get_values('dispersion')[-1]
assert complete.get_values('barter.searches')[1:].sum() > 4 * small_world.get_values('barter.searches')[1:].sum()
goods = [small_world.get_agents('traders', frame).values for frame in (0, 30)]
for good in ('good1', 'good2'):
    np.testing.assert_allclose(np.sum(goods[1][good]), np.sum(goods[0][good]))
assert small_world.get_values('utility')[-1] > small_world.get_values('utility')[0]

with expect_error(ValueError, 'topology'):
    WilhiteTradeNetworksSystem(n_agents=10, topology='ring', random_state=0).prepare()
