"""
# Produce market

Shoppers with lists of fruit and vegetables walk round a market, visiting a stall they have not seen yet every step
and buying whatever on their list it sells. The lists empty geometrically, because every stall stocks only part of the
produce, while the money spent saturates at the cost of the lists at the markups of the stalls visited.
"""

# %%
# A thousand shoppers want between one and eight of twelve kinds of produce, and each of nine stalls sells six kinds
# at its own markup of 1 to 30 percent. The default blueprint shows the mean number of items left on the lists and the
# mean money spent.

import math
from collections.abc import Mapping, Sequence
from math import comb
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

WHOLESALE_PRICES = (0.6, 0.5, 0.7, 0.9, 1.2, 1.5, 0.8, 0.4, 0.5, 0.3, 0.6, 1.0)
MAX_LIST_LENGTH = 8
MAX_MARKUP = 30


class ShopperView(AgentViewProtocol, Protocol):
    """Shopper as its rule sees it.

    It holds its `wanted` items, its `visited` stalls, its `missed` items, and its `spent`.
    """

    wanted: float
    visited: float
    missed: float
    spent: float


def _items_of(mask: int) -> list[int]:
    """Return the indices of the items in a bit mask."""
    return [item for item in range(len(WHOLESALE_PRICES)) if mask >> item & 1]


class ShopperElement(Element):
    """Shopper with a shopping list, who visits stalls by `ShoppingInteraction`.

    Args:
        label:
            The label of the agent or group.

        wanted:
            The bit mask of the items on the shopping list.

        visited:
            The bit mask of the stalls already visited.

        missed:
            The bit mask of the items given up.

        spent:
            The money spent.

        values:
            Further values by name, or `None` for none.

        n_members:
            The number of shoppers, or `None` for one.

        space:
            The space of the shoppers, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        wanted: Annotated[object, NN] = 0,
        visited: Annotated[object, NN] = 0,
        missed: Annotated[object, NN] = 0,
        spent: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.wanted = wanted
        self.visited = visited
        self.missed = missed
        self.spent = spent


class ShoppingInteraction(Interaction):
    """Shopping of every shopper, who visits one stall a step and buys what it wants there.

    A shopper only visits stalls it has not visited yet, and gives up the items that it has not found once it has
    visited every stall. A stall sells the kinds of produce of its stock at the wholesale price plus its markup, and the
    shopping holds the stock and the markup of every stall.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of shoppers.

        stalls:
            The path of the group of stalls.

        stock:
            The bit mask of the kinds of produce that every stall sells.

        markup:
            The relative markup of every stall on the wholesale prices.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        stalls: Role,
        stock: Annotated[npt.ArrayLike, PerMember('stalls'), NN] = 0.0,
        markup: Annotated[npt.ArrayLike, PerMember('stalls'), RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.stalls = stalls
        self.stock = stock
        self.markup = markup

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the shopping rule of every shopper.

        Args:
            context:
                The namespace of the shoppers and the stalls.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._shop)]

    def _shop(self, agent: ShopperView, system: SystemView) -> None:
        """Visit a random stall not visited yet and buy every wanted item that it sells.

        Args:
            agent:
                The shopper.

            system:
                The system.
        """
        wanted, visited = int(agent.wanted), int(agent.visited)
        if not wanted:
            return
        unvisited = [stall for stall in system.get_agents('stalls') if not visited >> int(stall.member or 0) & 1]
        if not unvisited:
            agent.missed, agent.wanted = wanted, 0
            return
        stall = unvisited[int(system.random_state.integers(len(unvisited)))]
        bought = wanted & int(system.get_parameter('stock', stall))
        agent.visited = visited | 1 << int(stall.member or 0)
        markup = system.get_parameter('markup', stall)
        agent.spent += (1 + markup) * sum(WHOLESALE_PRICES[item] for item in _items_of(bought))
        agent.wanted = wanted & ~bought


def _get_items_left(wanted: object) -> float:
    """Return the mean number of items left on the shoppers' lists, given as bit masks."""
    return float(np.mean([len(_items_of(int(mask))) for mask in np.asarray(wanted, dtype=float)]))


OBSERVABLES = (
    Observable('items_left', group='shoppers', variable='wanted', kind=_get_items_left),
    Observable('spent', group='shoppers', variable='spent'),
)


class ProduceMarketSystem(BaseSystem):
    """Hamill and Gilbert's produce market.

    Shoppers with lists of produce visit stalls at random. There are twelve kinds of fruit and vegetables. Every stall
    sells a random selection of them at its own markup of 1 to 30 percent on the wholesale prices, and every shopper
    wants between one and eight of them. The system has the groups `stalls` and `shoppers`, the mean number of items
    left on the lists `items_left`, and the mean money spent `spent`.

    Args:
        n_shoppers:
            The number of shoppers.

        n_stalls:
            The number of stalls.

        n_items_stocked:
            The number of kinds of produce that every stall sells.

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

    References:
        - Hamill and Gilbert 2016
    """

    _topics = ('market', 'agents', 'heterogeneity')

    def __init__(
        self,
        *,
        n_shoppers: int = 50,
        n_stalls: int = 9,
        n_items_stocked: int = 6,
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
        self.n_shoppers = n_shoppers
        self.n_stalls = n_stalls
        self.n_items_stocked = n_items_stocked

    @staticmethod
    def _get_random_masks(sizes: npt.NDArray[np.int64], rng: np.random.Generator) -> Array:
        """Return one bit mask per size.

        Each mask has that many distinct items chosen at random.
        """
        n_items = len(WHOLESALE_PRICES)
        masks = [sum(1 << int(item) for item in rng.choice(n_items, size, replace=False)) for size in sizes]
        return np.array(masks, dtype=float)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        stocks = self._get_random_masks(np.full(self.n_stalls, self.n_items_stocked), rng)
        markups = rng.integers(1, MAX_MARKUP + 1, self.n_stalls) / 100
        lists = self._get_random_masks(rng.integers(1, MAX_LIST_LENGTH + 1, self.n_shoppers), rng)
        stalls = Element('stalls', n_members=self.n_stalls)
        shoppers = ShopperElement('shoppers', wanted=lists, n_members=self.n_shoppers)
        return System(
            self.label,
            elements=[stalls, shoppers],
            interactions=[
                ShoppingInteraction('shopping', target='shoppers', stalls='stalls', stock=stocks, markup=markups),
            ],
        )


SYSTEM = 'produce_market'
N_SHOPPERS, N_STALLS, N_KINDS, MEAN_LIST = 1000, 9, 12, 4.5

system = ProduceMarketSystem(n_shoppers=N_SHOPPERS, n_stalls=N_STALLS, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=N_STALLS)

# %%
# Items left on the lists
# -----------------------
# A stall that sells `s` of the twelve kinds stocks any wanted item with probability `s / 12`, so after `t` visits an
# item is still wanted with probability `(1 - s / 12)^t` on average over the stocks, so the mean list of 4.5 items
# shrinks as `4.5 (1 - s / 12)^t` (dashed). The stocks of one market are fixed, though, and an item that `m` of the
# nine stalls do not sell survives `t` distinct visits with probability `C(m, t) / C(9, t)`. Summed over the lists,
# this exact expectation (solid) should match the simulation, including the floor left by kinds that no stall sells.

steps = np.arange(N_STALLS + 1)


def expected_left(trajectory, system):
    """Return the expected mean number of items left after every visit, for the stocks the shopping holds."""
    stocks = np.asarray(system.system_.get_params()['shopping__stock']).astype(int)
    lists = trajectory.get_agents('shoppers', 0).values['wanted'].astype(int)
    missing = np.array([sum(not stock >> kind & 1 for stock in stocks) for kind in range(N_KINDS)])
    wanted = np.array([[wish >> kind & 1 for kind in range(N_KINDS)] for wish in lists])
    survival = np.array([[comb(m, t) / comb(N_STALLS, t) for m in missing] for t in steps])
    return (wanted @ survival.T).mean(axis=0)


fig, (left, spent) = plt.subplots(1, 2, figsize=(10, 4))
for index, stocked in enumerate((3, 6, 9)):
    system = ProduceMarketSystem(
        n_shoppers=N_SHOPPERS,
        n_stalls=N_STALLS,
        n_items_stocked=stocked,
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=N_STALLS)
    color = f'C{index}'
    left.semilogy(steps, trajectory.get_values('items_left'), 'o', color=color, label=f'{stocked} kinds per stall')
    left.semilogy(steps, MEAN_LIST * (1 - stocked / N_KINDS) ** steps, '--', color=color, lw=0.8)
    left.semilogy(steps, expected_left(trajectory, system), color=color)
    spent.plot(steps, trajectory.get_values('spent'), 'o-', color=color, label=f'{stocked} kinds per stall')
left.set_ylim(1e-3, 10)
left.set_xlabel('stalls visited')
left.set_ylabel('mean items left')
left.set_title('Lists empty geometrically')
left.legend()
spent.set_xlabel('stalls visited')
spent.set_ylabel('mean money spent')
spent.set_title('Spending saturates')
spent.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, shopping lists only shrink until every shopper is done at the markups of the
# stalls, and the shopping holds the stock and the markup of every stall.

check_system(ProduceMarketSystem(n_shoppers=N_SHOPPERS, n_stalls=N_STALLS, random_state=0))


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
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


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    configured = _configured(system, observables=observables, random_state=0)
    return configured.prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


shrinking = _run(
    ProduceMarketSystem(n_shoppers=30, n_stalls=5, n_items_stocked=4, random_state=1).prepare().system_,
    6,
    observables=ProduceMarketSystem(random_state=0).prepare().observables_,
)
assert np.all(np.diff(shrinking.get_values('items_left')) <= 0)
assert shrinking.get_values('items_left')[-1] == 0
complete = _run(
    ProduceMarketSystem(n_shoppers=30, n_stalls=5, n_items_stocked=12, random_state=1).prepare().system_,
    1,
    observables=ProduceMarketSystem(random_state=0).prepare().observables_,
)
assert complete.get_values('items_left')[-1] == 0
initial = (
    ProduceMarketSystem(n_shoppers=30, n_stalls=5, n_items_stocked=12, random_state=1)
    .prepare()
    .system_.elements[1]
    .wanted
)
listed = (0.6, 0.5, 0.7, 0.9, 1.2, 1.5, 0.8, 0.4, 0.5, 0.3, 0.6, 1.0)
costs = np.array([sum(price for item, price in enumerate(listed) if int(mask) >> item & 1) for mask in initial])
ratio = _agents(complete, 'shoppers', 1)['spent'] / costs
assert np.all((ratio >= 1.01 - 1e-9) & (ratio <= 1.3 + 1e-9))

built = ProduceMarketSystem(n_shoppers=10, n_stalls=4, random_state=0).prepare().system_
assert np.shape(built.get_params()['shopping__markup']) == (4,)
empty = built.set_params(shopping__stock=np.zeros(4), random_state=0).prepare().simulate(horizon=5)
assert _agents(empty, 'shoppers', 5)['spent'].sum() == 0
