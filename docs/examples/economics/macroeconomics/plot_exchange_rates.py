"""
# Exchange rates

Hamill and Gilbert let a trading economy adjust in stages to a rise in its home prices. Prices move first and
trade volumes follow a stage later, so under a fixed exchange rate the balance of trade first swings into surplus,
the dearer exports still selling as before, and then into deficit once buyers turn away, the J-curve. A floating
rate depreciates at once instead, and the delayed fall of imports then carries the balance into surplus.
"""

# %%
# The economy starts in balance with the British trade volumes of 1999, and its home prices rise by 10 percent at the
# first stage. The exchange rate is fixed and both price elasticities of trade are `-1`. The blueprint shows the
# balance of trade over four stages.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class TradingEconomyElement(Element):
    """Open economy that trades with the World at an exchange rate, floating or fixed.

    Its states are the exchange rate `E` in World currency per unit of home currency, the export and import volumes
    `X` and `M`, and the home price `PH`. The adjustments of `ExchangeRatesSystem` hold the prices, volumes, and
    elasticities of the balanced start, the world price, the rise of home prices, and whether the rate floats, and its
    spending holds the import share, the demand, and the government spending, which the observables read.

    Args:
        label:
            The label of the economy.

        E:
            The exchange rate.

        X:
            The export volume.

        M:
            The import volume.

        PH:
            The home price of home-produced goods.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[object, RealSet.open(0, oo)] = 0.885,
        X: Annotated[object, RealSet.closed_open(0, oo)] = 32.0,
        M: Annotated[object, RealSet.closed_open(0, oo)] = 34.0,
        PH: Annotated[object, RealSet.open(0, oo)] = 1.2,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.X = X
        self.M = M
        self.PH = PH


def _balance(s: SimpleNamespace) -> Expression:
    """Return the balance of trade of the economy `home` at home prices, at the world price of the imports."""
    return s.home.X * s.home.PH - s.home.M * s.M_adjustment.world_price / s.home.E


def _get_real_rate(s: SimpleNamespace) -> Expression:
    """Return the real exchange rate.

    It is the home price level in World currency over the world price level, with the import share of the spending.
    """
    home, world_price, share = s.home, s.M_adjustment.world_price, s.spending.import_share
    price_level = world_price / home.E * share + home.PH * (1 - share)
    return price_level * home.E / world_price


def _get_output(s: SimpleNamespace) -> Expression:
    """Return the output, domestic demand and government spending of the spending plus net exports."""
    return s.spending.demand + s.spending.government + s.home.X - s.home.M


OBSERVABLES = (
    Observable('balance', _balance),
    Observable('real_rate', _get_real_rate),
    Observable('output', _get_output),
)


class ExchangeRatesSystem(BaseSystem):
    """Hamill and Gilbert's staged adjustment of trade and the exchange rate.

    The adjustment follows a rise in home prices. The economy starts in balance at the exchange rate
    `E = M * PW / (X * PH)`, in units of World currency per unit of Home currency, with the export and import volumes
    and prices of the United Kingdom in 1999 by default. Home prices rise by `inflation` at the first stage. At every
    stage a floating rate takes the value that balances the currency market at the current volumes, a fixed rate stays,
    and the volumes respond to the prices of the stage before with constant price elasticities. The book follows two
    stages, the default.

    The system has the economy `home`, the balance of trade at home prices `balance`, the real exchange rate
    `real_rate`, and the output `output`.

    Args:
        exports:
            The initial export volume.

        imports:
            The initial import volume.

        home_price:
            The home price of home-produced goods before the rise.

        inflation:
            The relative rise of the home prices.

        export_elasticity:
            The price elasticity of the exports.

        import_elasticity:
            The price elasticity of the imports.

        floating:
            Whether the exchange rate floats, or is fixed as in the Eurozone.

        demand:
            The private domestic demand, consumption and investment.

        government:
            The government spending.

        world_price:
            The world price level.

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

    _topics = ('international trade', 'exchange rate', 'discrete map')

    @staticmethod
    def _get_home_price(s: SimpleNamespace) -> Expression:
        """Return the home price after the rise."""
        price: Expression = s.get_value('home_price') * (1 + s.get_value('inflation'))
        return price

    @staticmethod
    def _exchange_rate(s: SimpleNamespace) -> Expression:
        """Return the rate that balances the currency market when it floats.

        It balances the market at the current volumes, and otherwise it is the rate. It reads the world price of the
        imports and the home price and the inflation of the price rise, where they live.
        """
        home, rise = s.get_value('home'), s.get_value('PH_adjustment')
        balancing = home.M * s.get_value('M_adjustment').world_price / (home.X * rise.home_price * (1 + rise.inflation))
        rate: Expression = where(s.get_value('floating') > 0, balancing, home.E)
        return rate

    @staticmethod
    def _get_exports(s: SimpleNamespace) -> Expression:
        """Return the export volume.

        It responds to the World price of the exports with a constant elasticity.
        """
        home = s.get_value('home')
        volume: Expression = s.get_value('exports') * (
            1 + s.get_value('export_elasticity') * (home.PH * home.E / s.get_value('export_price') - 1)
        )
        return volume

    @staticmethod
    def _get_imports(s: SimpleNamespace) -> Expression:
        """Return the import volume.

        It responds to the home price of the imports with a constant elasticity.
        """
        home = s.get_value('home')
        volume: Expression = s.get_value('imports') * (
            1
            + s.get_value('import_elasticity')
            * (s.get_value('world_price') / (home.E * s.get_value('import_price')) - 1)
        )
        return volume

    def __init__(
        self,
        *,
        exports: float = 32.0,
        imports: float = 34.0,
        home_price: float = 1.2,
        inflation: float = 0.1,
        export_elasticity: float = -1.0,
        import_elasticity: float = -1.0,
        floating: bool = True,
        demand: float = 52.0,
        government: float = 50.0,
        world_price: float = 1.0,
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
        self.exports = exports
        self.imports = imports
        self.home_price = home_price
        self.inflation = inflation
        self.export_elasticity = export_elasticity
        self.import_elasticity = import_elasticity
        self.floating = floating
        self.demand = demand
        self.government = government
        self.world_price = world_price

    def _get_adjustments(self, rate: float) -> list[Interaction]:
        """Return the maps of the home price, the exchange rate, and the trade volumes, and the spending.

        There is one map of each at every stage, and the balanced start sets the prices of the exports and the imports
        from the exchange rate `rate`. Every constant lives on one map, and the map of the exchange rate reads the
        prices of the others as `s.<label>.<name>`. The spending has no laws and holds the import share, the demand, and
        the government spending that the observables read.
        """
        return [
            Interaction(
                'PH_adjustment',
                constants={'home_price': self.home_price, 'inflation': self.inflation},
                laws=lambda s: [DynamicLaw(target=s.get_value('home.PH'), update=self._get_home_price(s))],
            ),
            Interaction(
                'E_adjustment',
                constants={'floating': float(self.floating)},
                laws=lambda s: [DynamicLaw(target=s.get_value('home.E'), update=self._exchange_rate(s))],
            ),
            Interaction(
                'X_adjustment',
                constants={
                    'exports': self.exports,
                    'export_price': self.home_price * rate,
                    'export_elasticity': self.export_elasticity,
                },
                laws=lambda s: [DynamicLaw(target=s.get_value('home.X'), update=self._get_exports(s))],
            ),
            Interaction(
                'M_adjustment',
                constants={
                    'imports': self.imports,
                    'import_price': self.world_price / rate,
                    'import_elasticity': self.import_elasticity,
                    'world_price': self.world_price,
                },
                laws=lambda s: [DynamicLaw(target=s.get_value('home.M'), update=self._get_imports(s))],
            ),
            Interaction(
                'spending',
                roles={'target': 'home'},
                constants={
                    'import_share': self.imports / (self.demand + self.government + self.exports - self.imports),
                    'demand': self.demand,
                    'government': self.government,
                },
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        rate = self.imports * self.world_price / (self.exports * self.home_price)
        home = TradingEconomyElement(
            'home',
            E=rate,
            X=self.exports,
            M=self.imports,
            PH=self.home_price,
        )

        return System(self.label, components=[home, *self._get_adjustments(rate)])


SYSTEM = 'exchange_rates'
EXPORTS, PRICE, RISE = 32.0, 1.2, 0.1


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/balance', name='balance of trade', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = ExchangeRatesSystem(floating=False)
trajectory = system.prepare().simulate(observers=[observer], horizon=4)

# %%
# Elasticities decide the sign
# ----------------------------
# Under a fixed rate the import prices do not move, so only exports respond: with the price rise `pi` and the export
# value `X0 PH0` of the start, the balance after adjustment is `X0 PH0 ((1 + pi) (1 + pi e_x) - 1)`, which turns
# negative once `|e_x| > 1 / (1 + pi)`, about 0.91. Under a floating rate the currency depreciates by the price rise at
# the first stage, export prices abroad stay put, and imports fall with `e_m`, so the balance becomes the surplus
# `-pi e_m X0 PH0 (1 + pi)`. The simulated balances should lie on both lines for every elasticity.


def run(elasticity, floating):
    """Return the trajectory of two stages of adjustment with equal elasticities."""
    system = ExchangeRatesSystem(floating=floating, export_elasticity=elasticity, import_elasticity=elasticity)
    return system.prepare().simulate(horizon=np.arange(3))


elasticities = -np.linspace(0.0, 1.5, 11)
grid = -np.linspace(0.0, 1.5, 100)
exact = {
    False: EXPORTS * PRICE * ((1 + RISE) * (1 + RISE * grid) - 1),
    True: -RISE * grid * EXPORTS * PRICE * (1 + RISE),
}
fig, (stages, sign) = plt.subplots(1, 2, figsize=(10, 4))
for floating, color in ((False, 'C0'), (True, 'C1')):
    name = 'floating' if floating else 'fixed'
    trajectory = run(-1.0, floating)
    stages.plot(trajectory.times, trajectory.get_values('balance'), 'o-', color=color, label=name)
    sign.plot(
        -elasticities,
        [run(elasticity, floating).get_values('balance')[-1] for elasticity in elasticities],
        'o',
        color=color,
    )
    sign.plot(-grid, exact[floating], color=color, lw=0.8, label=name)
stages.axhline(0, color='grey', lw=0.8)
stages.set_xticks([0, 1, 2])
stages.set_xlabel('stage')
stages.set_ylabel('balance of trade')
stages.set_title('Elasticities of -1: a J-curve under a fixed rate')
stages.legend()
sign.axhline(0, color='grey', lw=0.8)
sign.axvline(1 / (1 + RISE), color='C3', linestyle='--', label='|e_x| = 1 / (1 + pi)')
sign.set_xlabel('size of both elasticities |e|')
sign.set_ylabel('balance after adjustment')
sign.set_title('Simulation (dots) and exact balance (lines)')
sign.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. A rise of home prices tells the floating and the fixed story of the
# exchange rate, and the adjustments hold the rise, the elasticities, the government spending, and the world price.

check_system(ExchangeRatesSystem(floating=False))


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
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


observables = ExchangeRatesSystem().prepare().observables_
floating = _run(ExchangeRatesSystem().prepare().system_, 2, dt=1, observables=observables)
assert abs(floating.get_values('home.E')[-1] - 0.805) <= 1e-3
assert math.isclose(floating.get_values('home.M')[-1], 30.6, rel_tol=1e-6)
assert abs(floating.get_values('balance')[-1] - 4.2) <= 0.05
assert math.isclose(floating.get_values('real_rate')[-1], floating.get_values('real_rate')[0], rel_tol=1e-6)
assert math.isclose(floating.get_values('output')[-1], 103.4, rel_tol=1e-6)
fixed = _run(ExchangeRatesSystem(floating=False).prepare().system_, 2, dt=1, observables=observables)
assert set(fixed.get_values('home.E').round(9)) == {round(34 / (32 * 1.2), 9)}
assert math.isclose(fixed.get_values('home.X')[-1], 0.9 * 32, rel_tol=1e-6)
assert fixed.get_values('real_rate')[-1] > fixed.get_values('real_rate')[0]

built = ExchangeRatesSystem(inflation=0.2, export_elasticity=-0.5).prepare().system_
params = built.get_params()
assert (params['PH_adjustment__inflation'], params['X_adjustment__export_elasticity']) == (0.2, -0.5)
assert 'home__inflation' not in params
steady = built.set_params(PH_adjustment__inflation=0.0).prepare().simulate(horizon=2.0).get_values('home.PH')
assert math.isclose(steady[-1], steady[0], rel_tol=1e-6)

built = ExchangeRatesSystem().prepare().system_
assert built.get_params()['spending__government'] == 50.0
output = built.prepare().simulate(horizon=0.0).get_values('output')[0]
raised = built.set_params(spending__government=60.0).prepare().simulate(horizon=0.0).get_values('output')[0]
assert math.isclose(raised, output + 10.0, rel_tol=1e-6)

built = ExchangeRatesSystem().prepare().system_
params = built.get_params()
assert 'M_adjustment__world_price' in params
assert 'E_adjustment__world_price' not in params
rate = built.prepare().simulate(horizon=np.arange(2.0)).get_values('home.E')[1]
doubled = built.set_params(M_adjustment__world_price=2 * params['M_adjustment__world_price'])
assert math.isclose(doubled.prepare().simulate(horizon=np.arange(2.0)).get_values('home.E')[1], 2 * rate, rel_tol=1e-6)
