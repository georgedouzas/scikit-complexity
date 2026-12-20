"""
# Fair Food Program

The Coalition of Immokalee Workers presses tomato buyers to join the Fair Food Program, whose farms pay pickers more.
Buyers first agree to prefer member farms, then buy only from them once there are enough, and farms join when the
buyers outside the programme no longer need their tomatoes. Farms hold out for years and then join all at once.
"""

# %%
# Thirty buyers and twenty farms of random sizes share 1000 acres, and every buyer outside the programme joins it with
# probability 0.001 a period, for 5000 periods. The default blueprint shows the buyers and farms at every level.

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.economics.policy import PolicyRuleInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

OUTSIDE, COMMITTED, MEMBER = 0, 1, 2


class ProgramMemberView(AgentViewProtocol, Protocol):
    """Buyer or farm as the programme sees it.

    It holds its level and what it traded in the period.
    """

    level: float
    traded: float


class ProgramMemberElement(Element):
    """Tomato buyer or farm with its acres of tomatoes.

    It holds its level in the Fair Food Program and what it traded. A buyer needs acres of tomatoes every period and
    has the level 0 outside the programme, 1 when it buys from member farms first, and 2 when it buys only from member
    farms. A farm grows acres of tomatoes and has the level 0 outside the programme and 1 inside. The market holds the
    acres of every buyer and farm. `traded` is what a buyer bought or a farm sold in the period.

    Args:
        label:
            The label of the agent or group.

        level:
            The level of involvement in the programme.

        traded:
            The tomatoes bought or sold in the period.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'level'})

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[object, NN] = 0.0,
        traded: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.level = level
        self.traded = traded


class FairFoodMarketInteraction(PolicyRuleInteraction[SystemView]):
    """Tomato market and the Fair Food Program.

    Buyers and farms join the programme by the four rules of Chesney. Every period, in the order of the code of Chesney
    (2021, Section 7.6), every buyer outside the programme joins it at level 1 with the probability `pressure` (Rule 1).
    Every buyer at level 1, in random order, moves to level 2 when the member farms grow at least what the buyers at
    level 2 need plus its own need (Rule 2). The buyers then fill their needs in random order from the farms in random
    order, any farm at level 0, member farms first at level 1, and only member farms at level 2 (Rule 3). Finally every
    farm outside the programme joins it when it grows more than the buyers outside the programme need (Rule 4). Levels
    only rise.

    Args:
        label:
            The label of the market.

        phase:
            The phase the market acts in, or `None` for the default phase.

        shops:
            The path of the group of buyers.

        farms:
            The path of the group of farms.

        pressure:
            The probability per period that a buyer outside the programme joins it at level 1.

        need:
            The tomatoes every buyer needs every period, in acres.

        acres:
            The tomatoes every farm grows every period, in acres.
    """

    _reports: ClassVar[tuple[str, ...]] = ('committed_shops', 'member_shops', 'member_farms', 'unfulfilled', 'unsold')

    def __init__(
        self,
        label: str,
        *,
        phase: str | None = None,
        shops: Role,
        farms: Role,
        pressure: Annotated[float, RealSet.closed(0, 1)] = 0.001,
        need: Annotated[npt.ArrayLike, PerMember('shops'), RealSet.closed_open(0, oo)] = 0.0,
        acres: Annotated[npt.ArrayLike, PerMember('farms'), RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label, phase=phase)
        self.shops = shops
        self.farms = farms
        self.pressure = pressure
        self.need = need
        self.acres = acres

    @staticmethod
    def _buy(need: float, order: npt.NDArray[np.int64], left: Array) -> float:
        """Take a need from the farms in order and return the tomatoes bought.

        It lowers what the farms have left.
        """
        taken = np.minimum(left[order], np.maximum(need - np.concatenate(([0.0], np.cumsum(left[order])[:-1])), 0.0))
        left[order] -= taken
        return float(taken.sum())

    def _act(self, system: SystemView) -> None:
        """Run the four rules of one period.

        Args:
            system:
                The system view of the market.
        """
        rng = system.random_state
        shops = sorted(cast(list[ProgramMemberView], system.get_agents('shops')), key=lambda shop: shop.id)
        farms = sorted(cast(list[ProgramMemberView], system.get_agents('farms')), key=lambda farm: farm.id)
        need = np.array([system.get_parameter('need', shop) for shop in shops])
        shop_level = np.array([shop.level for shop in shops])
        acres = np.array([system.get_parameter('acres', farm) for farm in farms])
        farm_level = np.array([farm.level for farm in farms])
        joining = (shop_level == OUTSIDE) & (rng.random(len(shops)) < system.get_parameter('pressure'))
        shop_level = np.where(joining, float(COMMITTED), shop_level)
        for shop in rng.permutation(len(shops)):
            member_acres = acres[farm_level == 1].sum()
            if shop_level[shop] == COMMITTED and member_acres >= need[shop_level == MEMBER].sum() + need[shop]:
                shop_level[shop] = float(MEMBER)
        left, bought = acres.copy(), np.zeros(len(shops))
        for shop in rng.permutation(len(shops)):
            order = rng.permutation(len(farms))
            members, others = order[farm_level[order] == 1], order[farm_level[order] == 0]
            if shop_level[shop] == OUTSIDE:
                bought[shop] = self._buy(need[shop], order, left)
            elif shop_level[shop] == COMMITTED:
                bought[shop] = self._buy(need[shop], members, left)
                bought[shop] += self._buy(need[shop] - bought[shop], others, left)
            else:
                bought[shop] = self._buy(need[shop], members, left)
        for farm in range(len(farms)):
            if farm_level[farm] == 0 and acres[farm] > need[shop_level == OUTSIDE].sum():
                farm_level[farm] = 1.0
        for view, level, amount in zip(shops, shop_level, bought, strict=True):
            view.level, view.traded = float(level), float(amount)
        for grower, level, rest, grown in zip(farms, farm_level, left, acres, strict=True):
            grower.level, grower.traded = float(level), float(grown - rest)
        system.report('committed_shops', float(np.sum(shop_level == COMMITTED)))
        system.report('member_shops', float(np.sum(shop_level == MEMBER)))
        system.report('member_farms', float(np.sum(farm_level == 1)))
        system.report('unfulfilled', float((need - bought).sum()))
        system.report('unsold', float(left.sum()))


class FairFoodProgramSystem(BaseSystem):
    """Chesney's Fair Food Program.

    Pressure on tomato buyers draws farms into fair wages. The Coalition of Immokalee Workers presses tomato buyers to
    join the Fair Food Program, whose member farms pay pickers a penny more per pound. Buyers join at level 1, buying
    from member farms first, then move to level 2, buying only from member farms, once the member farms grow enough, and
    farms join when the buyers outside the programme need less than they grow. Buyers and farms have random sizes that
    share the acres of farmland, and the buyers need as much as the farms grow. This is the model of Chesney (2021,
    Sections 7.2 to 7.6), with the `floor` and `ceiling` of its NetLogo code, whose `sell_me` subtracts the last
    tomatoes of a farm from the buyer instead of adding them, which this system corrects. Farms hold out until most
    buyers have joined, then join in a cascade, a tipping point that comes later the more unequal the agents.

    The system has the groups `shops` and `farms` and the market `market`, whose reporters are the buyers at level 1
    `market.committed_shops` and level 2 `market.member_shops`, the member farms `market.member_farms`, the unfulfilled
    needs `market.unfulfilled`, and the unsold tomatoes `market.unsold`.

    Args:
        n_shops:
            The number of buyers.

        n_farms:
            The number of farms.

        acres:
            The acres of farmland, which the buyers need and the farms grow.

        pressure:
            The probability per period that a buyer outside the programme joins it at level 1.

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
        - Chesney 2021
    """

    _topics = ('fair trade', 'supply chain', 'agents', 'tipping point', 'labour standards', 'modern slavery')

    def __init__(
        self,
        *,
        n_shops: int = 30,
        n_farms: int = 20,
        acres: float = 1000.0,
        pressure: float = 0.001,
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
        self.n_shops = n_shops
        self.n_farms = n_farms
        self.acres = acres
        self.pressure = pressure

    @staticmethod
    def _get_sizes(count: int, acres: float, rng: np.random.Generator) -> tuple[Array, Array]:
        """Return random weights of the agents and their shares of the acres.

        The shares are `farm_size / total_sizes * acres`.
        """
        weights = rng.random(count)
        return weights, weights / weights.sum() * acres

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        _, needs = self._get_sizes(self.n_shops, self.acres, rng)
        _, grown = self._get_sizes(self.n_farms, self.acres, rng)
        shops = ProgramMemberElement('shops', n_members=self.n_shops)
        farms = ProgramMemberElement('farms', n_members=self.n_farms)
        market = FairFoodMarketInteraction(
            'market',
            shops='shops',
            farms='farms',
            pressure=self.pressure,
            need=np.floor(needs),
            acres=np.ceil(grown),
        )
        return System(self.label, elements=[shops, farms], interactions=[market])


SYSTEM = 'fair_food_program'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=20)
trajectory = FairFoodProgramSystem(random_state=0).prepare().simulate(horizon=5000, observers=[observer])

# %%
# The tipping point
# -----------------
# As in Fig. 7.4 of Chesney, the buyers committed to the programme should rise slowly, the member farms should stay
# at zero until few buyers remain outside, and then join in a cascade, after which every buyer moves to level 2.
# Across seeds, the period at which all farms have joined spreads widely.

times = np.asarray(trajectory.times)
tipping = []
for seed in range(10):
    farms = FairFoodProgramSystem(random_state=seed).prepare().simulate(horizon=5000).get_values('market.member_farms')
    tipping.append(np.argmax(farms == farms.max()))
fig, (levels, spread) = plt.subplots(1, 2, figsize=(10, 4))
levels.plot(times, trajectory.get_values('market.committed_shops'), label='buyers at level 1')
levels.plot(times, trajectory.get_values('market.member_shops'), label='buyers at level 2')
levels.plot(times, trajectory.get_values('market.member_farms'), label='member farms')
levels.set_xlabel('period')
levels.set_ylabel('agents')
levels.set_title('Joining the programme')
levels.legend()
spread.hist(tipping, bins=8)
spread.set_xlabel('period when the last farm joins')
spread.set_ylabel('runs')
spread.set_title('Tipping points over ten seeds')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, farms wait for most buyers to commit and then join together until every need
# is met, and farms of no land sell nothing. The first checks read the run above, which is the seeded run of 5000
# steps the former test made.

check_system(FairFoodProgramSystem(random_state=0))

farms, committed = trajectory.get_values('market.member_farms'), trajectory.get_values('market.committed_shops')
members = trajectory.get_values('market.member_shops')
first = int(np.argmax(farms > 0))
assert committed[first] + members[first] > 0.8 * 30
assert farms[-1] == 20
assert members[-1] == 30
assert int(np.argmax(farms == 20)) - int(np.argmax(farms >= 10)) < 100
assert trajectory.get_values('market.unfulfilled')[-1] <= 30
assert np.all(np.diff(farms[1:]) >= 0)

built = FairFoodProgramSystem(random_state=0).prepare().system_
landless = built.set_params(market__acres=np.zeros(len(built.get_params()['market__acres']))).prepare()
assert landless.simulate(horizon=2).get_agents('farms', 2).values['traded'].sum() == 0
