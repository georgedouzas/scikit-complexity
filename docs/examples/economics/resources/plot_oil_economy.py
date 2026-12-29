"""
# Oil economy

Meadows' oil company: capital extracts a nonrenewable resource and reinvests its profit, so the capital grows
exponentially while the oil is easy to reach. As the stock is drawn down the yield per unit of capital falls, profit
no longer covers depreciation, and the capital peaks and collapses, leaving oil in the ground. Finding more oil only
delays the peak by a few years.
"""

# %%
# The company starts with five units of capital and 1000 units of oil, sells at a price of 3, and reinvests up to 10
# percent of its capital a year, which lasts twenty years. The blueprint shows the capital, which rises, peaks, and
# declines over a century, together with the falling resource.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.economics.extraction import YIELD_LEVELS, get_efficiency, get_investment, harvest
from shared.general.dynamics import FlowInteraction, StockFlowSystem
from shared.general.dynamics.types import FlowTable
from skcomplex.analysis import loops
from skcomplex.components.laws.utils import series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, System
from skcomplex.types import Observable

OIL_YIELD = (0.0, 0.1, 0.25, 0.45, 0.65, 0.8, 0.9, 0.95, 0.98, 1.0, 1.0)


class OilEconomySystem(StockFlowSystem):
    """Meadows' oil economy, capital that grows on a nonrenewable resource.

    The capital collapses as the resource runs out. The capital grows exponentially while extraction is cheap, peaks as
    falling yields cut the profit, and declines with depreciation, leaving part of the resource in the ground. The
    system has the resource `oil.resource` and the capital `oil.capital`.

    Args:
        resource:
            The initial resource stock.

        capital:
            The initial capital.

        price:
            The price of the resource, used without a price table.

        cost:
            The operating cost per unit of capital.

        growth_goal:
            The largest investment per unit of capital.

        lifetime:
            The average lifetime of the capital.

        price_table:
            The price at the yields 0, 0.1, 0.2, 0.4, 0.6, 0.8, and 1, or `None` for a constant price.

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
        - Meadows 2008
    """

    _topics = ('nonrenewable resource', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        resource: float = 1000.0,
        capital: float = 5.0,
        price: float = 3.0,
        cost: float = 0.1,
        growth_goal: float = 0.1,
        lifetime: float = 20.0,
        price_table: Sequence[float] | None = None,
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
            element='oil',
            label=label,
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
        self.resource = resource
        self.capital = capital
        self.price = price
        self.cost = cost
        self.growth_goal = growth_goal
        self.lifetime = lifetime
        self.price_table = price_table

    @staticmethod
    def _get_oil_price(s: SimpleNamespace, yields: Sequence[float], prices: Sequence[float] | None) -> Expression:
        """Return the price of the oil, the constant `price` of the namespace or a table of the yield."""
        if prices is None:
            return s.get_value('price')
        return series(get_efficiency(s.get_value('oil'), yields), YIELD_LEVELS, prices)

    def _check(self) -> None:
        """Raise an error for a constant outside its allowed values.

        Raises:
            ValidationError:
                The price or the lifetime is not positive, or the cost or the growth goal is negative, named in the
                message.
        """
        super()._check()
        for name, value in (('price', self.price), ('lifetime', self.lifetime)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('cost', self.cost), ('growth_goal', self.growth_goal)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock by name."""
        return {
            'resource': self.resource,
            'capital': self.capital,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the stocks, by name."""
        return {
            'resource': RealSet.closed_open(0, oo),
            'capital': RealSet.closed_open(0, oo),
        }

    def _get_quantities(self) -> dict[str, str]:
        """Return the quantity every stock holds, by name."""
        return {
            'resource': 'oil',
            'capital': 'capital',
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'price': self.price,
            'cost': self.cost,
            'growth_goal': self.growth_goal,
            'lifetime': self.lifetime,
        }

    def _get_flows(self) -> FlowTable:
        """Return the extraction of the resource, the investment in capital, and its depreciation."""
        prices = None if self.price_table is None else tuple(float(value) for value in self.price_table)
        return {
            'extraction': ('resource', None, lambda s: harvest(s.get_value('oil'), OIL_YIELD)),
            'investment': (
                None,
                'capital',
                lambda s: get_investment(
                    s.get_value('oil'),
                    self._get_oil_price(s, OIL_YIELD, prices) * harvest(s.get_value('oil'), OIL_YIELD),
                    SimpleNamespace(cost=s.get_value('cost'), growth_goal=s.get_value('growth_goal')),
                ),
            ),
            'depreciation': ('capital', None, lambda s: s.get_value('oil.capital') / s.get_value('lifetime')),
        }


SYSTEM = 'oil_economy'
UNTIL = 100.0

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = OilEconomySystem().prepare().simulate(observers=[observer], horizon=np.arange(101.0))

# %%
# More oil, a later peak
# ----------------------
# With investment capped at 10 percent of capital a year, the capital doubles about every `ln 2 / (0.1 - 1 / 20)`, 14
# years, while the oil is plentiful, and the extraction grows with it. Doubling the initial resource should therefore
# delay the peak of extraction by roughly one doubling time rather than double the lifetime of the industry, and the
# capital, which outlives the falling extraction for a while, should peak later still but shift even less.

fig, (capital, extraction) = plt.subplots(1, 2, figsize=(10, 4))
for index, resource in enumerate((1000.0, 2000.0, 4000.0)):
    trajectory = OilEconomySystem(resource=resource).prepare().simulate(horizon=np.arange(0.0, UNTIL + 0.5 / 2, 0.5))
    times, stock = trajectory.times, trajectory.get_values('oil.capital')
    peak = times[stock.argmax()]
    capital.plot(times, stock, color=f'C{index}', label=f'resource {resource:.0f}, peak at {peak:.0f}')
    rate = -np.gradient(trajectory.get_values('oil.resource'), times)
    extraction.plot(
        times,
        rate,
        color=f'C{index}',
        label=f'resource {resource:.0f}, peak at {times[rate.argmax()]:.0f}',
    )
capital.set_xlabel('year')
capital.set_ylabel('capital')
capital.set_title('Capital peaks and collapses')
capital.legend(fontsize=8)
extraction.set_xlabel('year')
extraction.set_ylabel('extraction rate')
extraction.set_title('Each doubling of oil buys about 16 years')
extraction.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, the capital rises and falls with the resource and moves only through its
# flows, and the stock-and-flow and flow realizations of `shared.general.dynamics` keep their stocks.

check_system(OilEconomySystem())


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


def _simulate(system, *, until, dt=None, observables=(), random_state=None):
    """Return the trajectory of a system, prepared and simulated."""
    configured = _configured(system, observables=observables, random_state=random_state)
    return configured.prepare().simulate(_horizon(until, dt))


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _simulate(system, until=until, dt=dt, observables=observables, random_state=0)


def _run_monitored(system, dt, until, observed=None):
    """Return the trajectory of a system under a conservation monitor, with the observables of `observed`."""
    observables = [] if observed is None else list(observed.observables)
    configured = _configured(system, observables=observables)
    return configured.prepare().simulate(_horizon(until, dt), observers=[ConservationObserver()])


trajectory = _run(OilEconomySystem(), 100.0, dt=1.0)
assert np.all(np.diff(trajectory.get_values('oil.resource')) <= 1e-9)
capital = trajectory.get_values('oil.capital')
peak = int(np.argmax(capital))
assert 10 < peak < 90
assert capital[-1] < capital[peak] / 2

monitored = _run_monitored(OilEconomySystem().prepare().system_, 1.0, 100)
assert monitored.get_values('oil.investment').min() >= 0
assert math.isclose(monitored.get_values('oil.depreciation')[0], 5.0 / 20.0, rel_tol=1e-6)


# The former tests of the flows and the stock-and-flow systems of `shared.general.dynamics`.


# tests/systems/general/dynamics/test_flow.py
# ----------------------------------------------------------------------


def _population(flows, constants=None):
    """Return a population whose flows and their constants are given."""
    population = Element('population', states={'n': 10.0, 'm': 0.0})
    return System(
        components=[population, FlowInteraction('flows', target='population', flows=flows, constants=constants)],
    )


def test_flow_takes_from_one_stock_what_it_gives_to_the_other() -> None:
    """Test that a flow between two stocks keeps their total and is recorded under its name."""
    system = _population({'deaths': ('n', 'm', lambda s: s.get_value('d') * s.get_value('population.n'))}, {'d': 0.05})
    trajectory = system.prepare().simulate(horizon=np.arange(3.0))
    n, m = trajectory.get_values('population.n'), trajectory.get_values('population.m')
    np.testing.assert_allclose(n + m, 10.0)
    np.testing.assert_allclose(trajectory.get_values('population.deaths'), 0.05 * n)


def test_flows_hold_a_constant_they_share_once() -> None:
    """Test that two flows that read one constant compile it once, and `set_params` moves it."""
    flows = {
        'births': (None, 'n', lambda s: s.get_value('r') * s.get_value('population.n')),
        'deaths': ('n', None, lambda s: s.get_value('r') * s.get_value('population.n')),
    }
    system = _population(flows, {'r': 0.1})
    assert [name for name in system.prepare().constants_ if name.endswith('.r')] == ['flows.r']
    trajectory = system.set_params(flows__r=0.2).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('population.births'), 0.2 * trajectory.get_values('population.n'))


def test_flows_with_the_environment_close_a_loop_through_their_stock() -> None:
    """Test that births reinforce and deaths balance a population, as loops through each flow."""
    flows = {
        'births': (None, 'n', lambda s: s.get_value('b') * s.get_value('population.n')),
        'deaths': ('n', None, lambda s: s.get_value('d') * s.get_value('population.n')),
    }
    analysis = loops(_population(flows, {'b': 0.1, 'd': 0.05}).prepare())
    assert dict(zip(analysis.loops, analysis.polarities, strict=True)) == {
        ('population.n', 'population.births'): 'reinforcing',
        ('population.n', 'population.deaths'): 'balancing',
    }
    assert analysis.graph.edges['population.deaths', 'population.n']['sign'] == -1


def test_flow_of_no_stock_is_rejected() -> None:
    """Test that a flow that neither leaves nor enters a stock names itself."""
    with expect_error(ValidationError, "'leak' of 'flows' neither leaves nor enters"):
        _population({'leak': (None, None, lambda s: 1.0)}).prepare()


class TankSystem(StockFlowSystem):
    """A tank drained at a rate proportional to its level."""

    def __init__(
        self,
        level: float = 1.0,
        *,
        k: float = 0.5,
        label: str = 'system',
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label=label, solver=solver, backend=backend)
        self.level = level
        self.k = k

    def _get_element_label(self) -> str:
        return 'tank'

    def _get_stocks(self) -> dict[str, object]:
        return {'level': self.level}

    def _get_constants(self) -> dict[str, object]:
        return {'k': self.k}

    def _get_flows(self) -> FlowTable:
        return {'drain': ('level', None, lambda s: s.get_value('k') * s.get_value('tank.level'))}


def tub(inflow: float, outflow: float) -> StockFlowSystem:
    """Return a bathtub with a faucet and a drain."""
    return StockFlowSystem(
        stocks={'water': 50.0},
        flows={
            'faucet': (None, 'water', lambda s: s.get_value('inflow')),
            'drain': ('water', None, lambda s: s.get_value('outflow')),
        },
        constants={'inflow': inflow, 'outflow': outflow},
        element='tub',
    )


def test_stock_flow_bathtub_stays_level_and_reports_its_flows() -> None:
    """Test that equal faucet and drain keep the water constant and that the trajectory holds both flows."""
    trajectory = tub(5.0, 5.0).prepare().simulate(horizon=np.arange(11.0))
    np.testing.assert_allclose(trajectory.get_values('tub.water'), 50.0)
    assert {'tub.faucet', 'tub.drain'} <= set(trajectory.names)
    np.testing.assert_allclose(trajectory.get_values('tub.faucet'), 5.0)


def test_stock_flow_rejects_a_flow_of_an_unknown_stock() -> None:
    """Test that a flow of an undeclared stock names the flow and the stock."""
    system = StockFlowSystem(stocks={'water': 1.0}, flows={'leak': ('oil', None, lambda s: 1.0)})
    with expect_error(ValidationError, r"'leak'.*'oil'"):
        system.prepare()


def test_stock_flow_between_stocks_keeps_the_total() -> None:
    """Test that flows between stocks keep their total."""
    system = StockFlowSystem(
        stocks={'a': 10.0, 'b': 0.0},
        flows={
            'forth': ('a', 'b', lambda s: 0.3 * s.get_value('stocks.a')),
            'back': ('b', 'a', lambda s: 0.1 * s.get_value('stocks.b')),
        },
    )
    trajectory = system.prepare().simulate(horizon=np.arange(41.0))
    np.testing.assert_allclose(trajectory.get_values('stocks.a') + trajectory.get_values('stocks.b'), 10.0, rtol=1e-9)
    assert np.allclose(trajectory.get_values('stocks.a')[-1], 2.5, rtol=1e-3, atol=0)


def test_stock_flow_subclass_takes_its_own_constants() -> None:
    """Test that a subclass lists its own constants and drains its tank exponentially."""
    system = TankSystem()
    assert sorted(system.get_params(deep=False)) == ['backend', 'k', 'label', 'level', 'solver']
    trajectory = system.prepare().simulate(horizon=np.arange(3.0))
    assert np.allclose(trajectory.get_values('tank.level')[-1], np.exp(-1.0), rtol=1e-5, atol=0)
    assert 'tank.drain' in trajectory.names


def test_stock_flow_flows_with_the_environment_have_one_stock() -> None:
    """Test that a flow into the system and one out of it each change one stock, booked against the environment."""
    system = StockFlowSystem(
        stocks={'grain': 5.0},
        flows={'harvest': (None, 'grain', lambda s: 2.0), 'release': ('grain', None, lambda s: 2.0)},
    )
    trajectory = system.prepare().simulate(horizon=np.arange(4.0))
    np.testing.assert_allclose(trajectory.get_values('stocks.grain'), 5.0)
    np.testing.assert_allclose(trajectory.get_values('stocks.release'), 2.0)
    matrix = loops(trajectory, kind='flow-matrix')
    assert matrix.holders == ('environment', 'stocks.grain')
    np.testing.assert_allclose(matrix.matrix, [[-2.0, 2.0], [2.0, -2.0]])


def test_stock_flow_rejects_a_flow_of_no_stock() -> None:
    """Test that a flow that neither leaves nor enters a stock names the flow."""
    system = StockFlowSystem(stocks={'grain': 1.0}, flows={'pass': (None, None, lambda s: 1.0)})
    with expect_error(ValidationError, r"'pass' .* neither leaves nor enters"):
        system.prepare()


def test_stock_flow_rejects_a_negative_stock_it_allows_only_nonnegative() -> None:
    """Test that a stock allowed only nonnegative values rejects a negative one."""
    system = StockFlowSystem(
        stocks={'level': -1.0},
        flows={'drain': ('level', None, lambda s: s.get_value('tank.level'))},
        allowed={'level': RealSet.closed_open(0, oo)},
        element='tank',
    )
    with expect_error(ValidationError, 'level'):
        system.prepare()


def test_stock_flow_keeps_the_quantity_of_a_stock() -> None:
    """Test that the conservation monitor follows the quantity a stock holds."""
    system = StockFlowSystem(
        stocks={'water': 1.0},
        flows={'drain': ('water', None, lambda s: s.get_value('tub.water'))},
        quantities={'water': 'water'},
        element='tub',
    )
    monitor = ConservationObserver()
    system.prepare().simulate(observers=[monitor], horizon=np.arange(2.0))
    assert np.allclose(monitor.totals_['water'], np.exp(-1.0), rtol=1e-4, atol=0)


# ----------------------------------------------------------------------


test_flow_takes_from_one_stock_what_it_gives_to_the_other()
test_flows_hold_a_constant_they_share_once()
test_flows_with_the_environment_close_a_loop_through_their_stock()
test_flow_of_no_stock_is_rejected()
test_stock_flow_bathtub_stays_level_and_reports_its_flows()
test_stock_flow_rejects_a_flow_of_an_unknown_stock()
test_stock_flow_between_stocks_keeps_the_total()
test_stock_flow_subclass_takes_its_own_constants()
test_stock_flow_flows_with_the_environment_have_one_stock()
test_stock_flow_rejects_a_flow_of_no_stock()
test_stock_flow_rejects_a_negative_stock_it_allows_only_nonnegative()
test_stock_flow_keeps_the_quantity_of_a_stock()
