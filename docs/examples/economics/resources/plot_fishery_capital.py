"""
# Fishery capital

Meadows' fishing fleet: the fleet grows on the profit of its catch, and the fish regenerate fastest at intermediate
stocks. When the catch per boat falls steeply as fish get scarce, the fleet and the stock settle into a sustainable
equilibrium. Better fishing technology, which keeps the catch high at low stocks, lets the fleet overshoot, and the
fish and then the fleet collapse.
"""

# %%
# The fleet starts with five units of capital on a stock of 1000 fish, the catch per unit of capital falls with the
# square of the stock, and the fleet reinvests up to 10 percent a year. The blueprint shows the stock and the fleet
# approaching their equilibrium after damped oscillations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.economics.extraction import RESOURCE_LEVELS, YIELD_LEVELS, get_efficiency, get_investment, harvest
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity

FISH_YIELD = (0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49, 0.64, 0.81, 1.0)


REGENERATION = (0.0, 0.25, 0.4, 0.48, 0.5, 0.5, 0.48, 0.4, 0.3, 0.15, 0.0)


PRICE_BY_YIELD = (10.0, 7.0, 5.0, 3.0, 2.0, 1.5, 1.2)


class FisheryElement(Element):
    """Capital that harvests a regenerating resource.

    Its price rises as the yield falls. The resource regenerates at a rate per unit of stock that is a hump-shaped table
    of the stock, zero when it is empty or full. The harvest is the capital times the yield per unit of capital, a table
    of the stock. The fishery holds the stocks, and transfers within it of the system move the resource and the
    capital, read the tables, and hold the cost, the growth goal, and the lifetime of the capital.

    Args:
        label:
            The label of the fishery.

        resource:
            The initial resource stock.

        capital:
            The initial capital.
    """

    def __init__(
        self,
        label: str,
        *,
        resource: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 1000.0,
        capital: Annotated[float, RealSet.closed_open(0, oo), Quantity('capital')] = 5.0,
    ) -> None:
        super().__init__(label)
        self.resource = resource
        self.capital = capital


class FisheryCapitalSystem(BaseSystem):
    """Meadows' fishing fleet, capital that grows on a renewable resource.

    The capital can overshoot the resource. The capital grows while the harvest pays, and the outcome depends on the
    yield per unit of capital. With the default yield, which falls with the square of the stock, the fleet and the stock
    settle at an equilibrium. A technology that keeps the yield high at low stocks lets the fleet overshoot, and the
    stock and then the fleet collapse. The system has the resource `fishery.resource` and the capital `fishery.capital`.

    Args:
        resource:
            The initial resource stock.

        capital:
            The initial capital.

        cost:
            The operating cost per unit of capital.

        growth_goal:
            The largest investment per unit of capital.

        lifetime:
            The average lifetime of the capital.

        yield_table:
            The yield per unit of capital at the resource levels 0, 100, ..., 1000.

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

    _topics = ('renewable resource', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        resource: float = 1000.0,
        capital: float = 5.0,
        cost: float = 1.0,
        growth_goal: float = 0.1,
        lifetime: float = 20.0,
        yield_table: Sequence[float] = FISH_YIELD,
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
        self.resource = resource
        self.capital = capital
        self.cost = cost
        self.growth_goal = growth_goal
        self.lifetime = lifetime
        self.yield_table = yield_table

    @staticmethod
    def _get_fish_revenue(holder: SimpleNamespace, yields: Sequence[float], prices: Sequence[float]) -> Expression:
        """Return the revenue of the harvest at the price, a table of the yield."""
        return series(
            get_efficiency(holder, yields),
            YIELD_LEVELS,
            prices,
        ) * harvest(holder, yields)

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        fishery = FisheryElement('fishery', resource=self.resource, capital=self.capital)
        yields, regenerations, prices = tuple(float(value) for value in self.yield_table), REGENERATION, PRICE_BY_YIELD

        fish = Interaction(
            'fish',
            laws=lambda s: [
                DynamicLaw(
                    target={s.get_value('fishery.resource'): +1},
                    rate=s.get_value('fishery.resource')
                    * series(s.get_value('fishery.resource'), RESOURCE_LEVELS, regenerations),
                    label='regeneration',
                ),
                DynamicLaw(
                    target={s.get_value('fishery.resource'): -1},
                    rate=harvest(s.get_value('fishery'), yields),
                    label='harvest',
                ),
            ],
        )
        investment = Interaction(
            'investment',
            constants={'cost': self.cost, 'growth_goal': self.growth_goal},
            laws=lambda s: [
                DynamicLaw(
                    target={s.get_value('fishery.capital'): +1},
                    rate=get_investment(
                        s.get_value('fishery'),
                        self._get_fish_revenue(s.get_value('fishery'), yields, prices),
                        SimpleNamespace(cost=s.get_value('cost'), growth_goal=s.get_value('growth_goal')),
                    ),
                    label='investment',
                ),
            ],
        )
        depreciation = Interaction(
            'depreciation',
            constants={'lifetime': self.lifetime},
            laws=lambda s: [
                DynamicLaw(
                    target={s.get_value('fishery.capital'): -1},
                    rate=s.get_value('fishery.capital') / s.get_value('lifetime'),
                    label='depreciation',
                ),
            ],
        )
        return System(
            self.label,
            components=[fishery, fish, investment, depreciation],
        )


SYSTEM = 'fishery_capital'
UNTIL = 150.0
TECHNOLOGY = (0.0, 0.5, 0.8, 0.9, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = FisheryCapitalSystem().prepare().simulate(observers=[observer], horizon=np.arange(UNTIL + 1))

# %%
# Equilibrium or overshoot
# ------------------------
# In the stock-fleet plane, the default yield should spiral into a fixed point where regeneration equals the catch and
# the profit only replaces depreciation. With the yield table of better technology, which halves the catch only when
# almost no fish are left, the fleet should keep investing as the stock falls and drive both towards zero.

improved = FisheryCapitalSystem(yield_table=TECHNOLOGY).prepare().simulate(horizon=np.arange(UNTIL + 1))
runs = {'catch falls with the stock': trajectory, 'better technology': improved}
fig, (plane, fleet) = plt.subplots(1, 2, figsize=(10, 4))
for index, (name, trajectory) in enumerate(runs.items()):
    resource, capital = trajectory.get_values('fishery.resource'), trajectory.get_values('fishery.capital')
    plane.plot(resource, capital, color=f'C{index}', label=name)
    plane.plot(resource[-1], capital[-1], 'o', color=f'C{index}')
    fleet.plot(trajectory.times, capital, color=f'C{index}', label=name)
plane.set_xlabel('fish stock')
plane.set_ylabel('fleet capital')
plane.set_title('Stock against fleet')
plane.legend()
fleet.set_xlabel('year')
fleet.set_ylabel('fleet capital')
fleet.set_title('Sustainable fleet or overshoot and collapse')
fleet.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, the default fleet settles while a fleet that keeps high yields depletes the
# stock, the capital moves only through its flows, and the cost and the lifetime are constants of those flows.

check_system(FisheryCapitalSystem())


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


settled = _run(FisheryCapitalSystem(), 200.0, dt=1.0)
assert np.ptp(settled.get_values('fishery.resource')[-20:]) < 1.0
assert settled.get_values('fishery.resource')[-1] > 100.0
efficient = tuple(np.sqrt(np.arange(11) / 10).round(3))
collapsed = _run(FisheryCapitalSystem(yield_table=efficient), 200.0, dt=1.0)
assert collapsed.get_values('fishery.resource')[-1] < 1.0
assert collapsed.get_values('fishery.capital')[-1] < collapsed.get_values('fishery.capital').max() / 10

monitored = _run_monitored(FisheryCapitalSystem().prepare().system_, 1.0, 100)
assert monitored.get_values('fishery.investment').min() >= 0
assert math.isclose(monitored.get_values('fishery.depreciation')[0], 5.0 / 20.0, rel_tol=1e-6)

built = FisheryCapitalSystem(cost=2.0, lifetime=10.0).prepare().system_
params = built.get_params()
assert (params['investment__cost'], params['investment__growth_goal'], params['depreciation__lifetime']) == (
    2.0,
    0.1,
    10.0,
)
assert 'fishery__lifetime' not in params
idle = built.set_params(investment__growth_goal=0.0).prepare().simulate(horizon=_horizon(10, 10))
assert np.isclose(idle.get_values('fishery.capital')[-1], 5.0 * np.exp(-1.0), rtol=1e-3)
